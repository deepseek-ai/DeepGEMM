#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/sm120_utils.cuh>
#include <deep_gemm/mma/sm120.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsCompressedLogits,
          uint32_t BLOCK_Q, uint32_t kQMult, uint32_t BLOCK_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
void sm120_fp8_mqa_logits(const uint32_t seq_len, const uint32_t seq_len_kv,
                          const uint32_t max_seqlen_k, const uint32_t stride_logits,
                          const uint32_t kv_splits,
                          uint32_t* cu_seq_len_k_start,
                          uint32_t* cu_seq_len_k_end,
                          logits_dtype_t* logits,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_kv_scales,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1200)) or defined(__CLION_IDE__)
    // Warp-specialized mma.sync m16n8k32 FP8 (no block_scale).
    // 8 math warps (256 threads) + 4 TMA warps (128 threads) = 384 total.
    // Each math warp: 1 M-tile (16 KV rows) × all N-tiles, in-warp 2-shfl reduction.
    // Global stores are fire-and-forget on SM120a — no epilogue warps needed.

    using namespace mma::sm120;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    static constexpr uint32_t MMA_M = FP8_MMA_M;
    static constexpr uint32_t MMA_N = FP8_MMA_N;
    static constexpr uint32_t MMA_K = FP8_MMA_K;
    static constexpr uint32_t kKSteps = kHeadDim / MMA_K;
    static constexpr uint32_t kNTilesPerQ = kNumHeads / MMA_N;
    static constexpr uint32_t kNumMathWarps = kNumMathThreads / 32;

    DG_STATIC_ASSERT(kNumTMAThreads == 128 and kNumMathThreads == 256, "Expected 256 math + 128 TMA");
    DG_STATIC_ASSERT(BLOCK_KV == kNumMathWarps * MMA_M, "BLOCK_KV = warps × MMA_M");
    DG_STATIC_ASSERT(kHeadDim % MMA_K == 0 and kNumHeads % MMA_N == 0, "Alignment");

    // Must match the TMA descriptor's swizzle (host passes swizzle_mode = head_dim)
    static constexpr uint32_t kSwizzleMode = kHeadDim;
    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static constexpr uint32_t kSMEMKBytes = kHeadDim;

    static constexpr uint32_t kEffBlockQ = BLOCK_Q * kQMult;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = kEffBlockQ * kNumHeads * kHeadDim * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = kEffBlockQ * kNumHeads * sizeof(float);
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = BLOCK_KV * kHeadDim * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_KV_SCALE_SIZE_PER_STAGE = BLOCK_KV * sizeof(float);

    const auto num_q_blocks = math::ceil_div(seq_len, kEffBlockQ);

    // Prefetch TMA descriptors
    if (threadIdx.x / 32 == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_kv_scales);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
    }
    __syncwarp();

    // SMEM layout
    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_Q_SIZE_PER_STAGE % kSwizzleAlignment == 0, "Unaligned TMA swizzling");
    DG_STATIC_ASSERT(SMEM_KV_SIZE_PER_STAGE % kSwizzleAlignment == 0, "Unaligned TMA swizzling");

    // Place TMA-swizzled buffers (smem_q, smem_kv) first so both stay
    // kSwizzleAlignment-aligned even when kEffBlockQ * kNumHeads * 4 is not.
    auto smem_q = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_Q_SIZE_PER_STAGE * i);
    });
    auto smem_kv = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer +
            SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * i);
    });
    auto smem_weights = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer +
            SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
            SMEM_WEIGHT_SIZE_PER_STAGE * i);
    });
    auto smem_kv_scales = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer +
            SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
            SMEM_WEIGHT_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SCALE_SIZE_PER_STAGE * i);
    });
    // Per-Q-stage [ks, ke] spans in SMEM (96 B for kEffBlockQ=12) when kQMult > 1
    // avoid pinning 2 * kEffBlockQ registers across the inner MMA loop (0 spills).
    // For kQMult == 1, seq_k_{start,end}[BLOCK_Q] stay in registers (matching baseline).
    static constexpr uint32_t SMEM_SPAN_SIZE_PER_STAGE =
        (kQMult > 1) ? (kEffBlockQ * 2 * sizeof(uint32_t)) : 0u;
    auto smem_k_spans = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(smem_buffer +
            SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
            SMEM_WEIGHT_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SCALE_SIZE_PER_STAGE * kNumKVStages +
            SMEM_SPAN_SIZE_PER_STAGE * i);
    });

    // Barriers (8-byte aligned after uint32_t spans)
    auto barrier_ptr = reinterpret_cast<Barrier*>(
        smem_buffer + math::constexpr_align(
            SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
            SMEM_WEIGHT_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SCALE_SIZE_PER_STAGE * kNumKVStages +
            SMEM_SPAN_SIZE_PER_STAGE * kNumQStages, 8u));
    auto full_q_barriers   = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + i; });
    auto empty_q_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages + i); });
    auto full_kv_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages * 2 + i); });
    auto empty_kv_barriers = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages * 2 + kNumKVStages + i); });

    // Init barriers
    const bool is_tma_load_warp = kNumMathThreads <= threadIdx.x and threadIdx.x < kNumMathThreads + 32;
    if (is_tma_load_warp and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++ i) {
            full_q_barriers[i]->init(1);
            empty_q_barriers[i]->init(kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++ i) {
            full_kv_barriers[i]->init(1);
            empty_kv_barriers[i]->init(kNumMathThreads);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    // Register reconfig
    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = 232;

    // Task scheduler:
    // - kQMult > 1: persistent 1D grid (num_sms, 1, 1) over (block_q, kv_split)
    //   pairs so all active CTAs fill full waves with zero empty grid slots.
    // - kQMult == 1: 2D grid (num_sms, kv_splits, 1) matching baseline register
    //   footprint (uses gridDim.y / blockIdx.y with zero extra live registers).
    const uint32_t total_tasks = (kQMult > 1) ? (num_q_blocks * kv_splits) : num_q_blocks;
    uint32_t task_idx = blockIdx.x, q_iter_idx = 0;
    const auto get_next_task = [&]() -> cute::tuple<uint32_t, uint32_t> {
        return {task_idx + kNumSMs, q_iter_idx + 1};
    };
    const auto decode_task = [&](const uint32_t& cur_task) -> cute::tuple<uint32_t, uint32_t> {
        if constexpr (kQMult > 1) {
            return {cur_task / kv_splits, cur_task % kv_splits};
        } else {
            return {cur_task, blockIdx.y};
        }
    };
    uint32_t seq_k_start[kQMult == 1 ? BLOCK_Q : 1];
    uint32_t seq_k_end[kQMult == 1 ? BLOCK_Q : 1];
    const auto load_schedule = [&](const uint32_t& cur_task, const uint32_t& q_iter_offset = 0) -> cute::tuple<uint32_t, uint32_t, uint32_t, uint32_t> {
        CUTE_TIE_DECL(decode_task(cur_task), block_q_idx, kv_split_idx);
        const uint32_t eff_kv_splits = (kQMult > 1) ? kv_splits : gridDim.y;
        uint32_t start = cute::numeric_limits<uint32_t>::max();
        uint32_t end = cute::numeric_limits<uint32_t>::min();
        #pragma unroll
        for (uint32_t i = 0; i < kEffBlockQ; ++ i) {
            const auto q_idx = min(block_q_idx * kEffBlockQ + i, seq_len - 1);
            const uint32_t ks = __ldg(cu_seq_len_k_start + q_idx);
            const uint32_t ke = __ldg(cu_seq_len_k_end + q_idx);
            if constexpr (kQMult == 1) {
                seq_k_start[i] = ks;
                seq_k_end[i] = ke;
            }
            start = min(start, min(ks, seq_len_kv));
            end = max(end, min(ke, seq_len_kv));
        }
        start = start / 4 * 4;
        // Partition this q-block's KV blocks across the eff_kv_splits cooperating tasks.
        const uint32_t total_kv_blocks = end > start ? math::ceil_div(end - start, BLOCK_KV) : 0u;
        const uint32_t chunk = math::ceil_div(total_kv_blocks, eff_kv_splits);
        const uint32_t kv_block_begin = kv_split_idx * chunk;
        const uint32_t split_count = kv_block_begin < total_kv_blocks
            ? min(chunk, total_kv_blocks - kv_block_begin) : 0u;
        const uint32_t split_start = start + kv_block_begin * BLOCK_KV;
        return {(q_iter_idx + q_iter_offset) % kNumQStages,
                ((q_iter_idx + q_iter_offset) / kNumQStages) & 1,
                split_start, split_count};
    };

    // KV pipeline
    uint32_t num_total_kv_blocks = 0;
    const auto get_kv_pipeline = [&](const uint32_t& kv_block_idx) -> cute::tuple<uint32_t, uint32_t> {
        return {
            (num_total_kv_blocks + kv_block_idx) % kNumKVStages,
            ((num_total_kv_blocks + kv_block_idx) / kNumKVStages) & 1
        };
    };

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    if (threadIdx.x >= kNumMathThreads) {
        // TMA warps
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
        if (not is_tma_load_warp)
            return;

        const auto& issue_tma_q = [&](const uint32_t& stage_idx, const uint32_t& block_idx) {
            if constexpr (kQMult > 1 and kIsCompressedLogits) {
                uint32_t* spans = smem_k_spans[stage_idx];
                #pragma unroll 1
                for (uint32_t i = 0; i < kEffBlockQ; ++ i) {
                    const auto q_idx = min(block_idx * kEffBlockQ + i, seq_len - 1);
                    // Use asm-volatile st.shared so NVVM preserves ordering after
                    // empty_q_barriers->wait() and before full_q_barriers->arrive().
                    ptx::st_shared(spans + i, __ldg(cu_seq_len_k_start + q_idx));
                    ptx::st_shared(spans + kEffBlockQ + i, __ldg(cu_seq_len_k_end + q_idx));
                }
            }
            #pragma unroll
            for (uint32_t m = 0; m < kQMult; ++ m) {
                const uint32_t host_blk = block_idx * kQMult + m;
                tma::copy<kHeadDim, BLOCK_Q * kNumHeads, kHeadDim>(
                    &tensor_map_q, full_q_barriers[stage_idx],
                    smem_q[stage_idx] + m * BLOCK_Q * kNumHeads * kHeadDim,
                    0, host_blk * BLOCK_Q * kNumHeads);
                tma::copy<kNumHeads, BLOCK_Q, 0>(
                    &tensor_map_weights, full_q_barriers[stage_idx],
                    smem_weights[stage_idx] + m * BLOCK_Q * kNumHeads,
                    0, host_blk * BLOCK_Q);
            }
            full_q_barriers[stage_idx]->arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
        };
        if constexpr (kNumQStages == 1) {
            if (cute::elect_one_sync()) {
                // Skip zero-work splits/blocks before issuing Q TMA so ragged or
                // causal batches with split_cap >= 16 never load unused Q tiles.
                uint32_t cur_kv_start = 0, cur_num_kv_blocks = 0;
                while (task_idx < total_tasks) {
                    CUTE_TIE_DECL(load_schedule(task_idx, 0), q_s, q_p, ks_start, n_kv);
                    (void)q_s;
                    (void)q_p;
                    if (n_kv > 0) {
                        cur_kv_start = ks_start;
                        cur_num_kv_blocks = n_kv;
                        break;
                    }
                    task_idx += kNumSMs;
                }
                if (task_idx < total_tasks)
                    issue_tma_q(0, cute::get<0>(decode_task(task_idx)));

                while (task_idx < total_tasks) {
                    #pragma unroll
                    for (uint32_t kv_block_idx = 0; kv_block_idx < cur_num_kv_blocks; ++ kv_block_idx) {
                        CUTE_TIE_DECL(get_kv_pipeline(kv_block_idx), kv_stage_idx, kv_phase);
                        empty_kv_barriers[kv_stage_idx]->wait(kv_phase ^ 1);

                        tma::copy<kHeadDim, BLOCK_KV, kHeadDim>(
                            &tensor_map_kv, full_kv_barriers[kv_stage_idx],
                            smem_kv[kv_stage_idx], 0, cur_kv_start + kv_block_idx * BLOCK_KV);
                        tma::copy<BLOCK_KV, 1, 0>(
                            &tensor_map_kv_scales, full_kv_barriers[kv_stage_idx],
                            smem_kv_scales[kv_stage_idx], cur_kv_start + kv_block_idx * BLOCK_KV, 0);
                        full_kv_barriers[kv_stage_idx]->arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_KV_SCALE_SIZE_PER_STAGE);
                    }
                    num_total_kv_blocks += cur_num_kv_blocks;

                    task_idx += kNumSMs;
                    cur_num_kv_blocks = 0;
                    while (task_idx < total_tasks) {
                        CUTE_TIE_DECL(load_schedule(task_idx, 0), q_s, q_p, ks_start, n_kv);
                        (void)q_s;
                        (void)q_p;
                        if (n_kv > 0) {
                            cur_kv_start = ks_start;
                            cur_num_kv_blocks = n_kv;
                            break;
                        }
                        task_idx += kNumSMs;
                    }
                    if (task_idx < total_tasks) {
                        q_iter_idx += 1;
                        const uint32_t next_q_phase = q_iter_idx & 1;
                        empty_q_barriers[0]->wait(next_q_phase ^ 1);
                        issue_tma_q(0, cute::get<0>(decode_task(task_idx)));
                    }
                }
            }
        } else {
            if (cute::elect_one_sync() and task_idx < total_tasks)
                issue_tma_q(0, cute::get<0>(decode_task(task_idx)));

            if (cute::elect_one_sync()) {
                while (task_idx < total_tasks) {
                    CUTE_TIE_DECL(load_schedule(task_idx, 1), q_stage_idx, q_phase, kv_start, num_kv_blocks);

                    empty_q_barriers[q_stage_idx]->wait(q_phase ^ 1);

                    if (const auto& next_task_idx = cute::get<0>(get_next_task()); next_task_idx < total_tasks)
                        issue_tma_q(q_stage_idx, cute::get<0>(decode_task(next_task_idx)));

                    #pragma unroll
                    for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++ kv_block_idx) {
                        CUTE_TIE_DECL(get_kv_pipeline(kv_block_idx), kv_stage_idx, kv_phase);
                        empty_kv_barriers[kv_stage_idx]->wait(kv_phase ^ 1);

                        tma::copy<kHeadDim, BLOCK_KV, kHeadDim>(
                            &tensor_map_kv, full_kv_barriers[kv_stage_idx],
                            smem_kv[kv_stage_idx], 0, kv_start + kv_block_idx * BLOCK_KV);
                        tma::copy<BLOCK_KV, 1, 0>(
                            &tensor_map_kv_scales, full_kv_barriers[kv_stage_idx],
                            smem_kv_scales[kv_stage_idx], kv_start + kv_block_idx * BLOCK_KV, 0);
                        full_kv_barriers[kv_stage_idx]->arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_KV_SCALE_SIZE_PER_STAGE);
                    }
                    num_total_kv_blocks += num_kv_blocks;

                    CUTE_TIE(get_next_task(), task_idx, q_iter_idx);
                }
            }
        }
    } else {
        // Math warps
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto& thread_idx = threadIdx.x % kNumMathThreads;
        const auto& warp_idx = __shfl_sync(0xffffffff, thread_idx / 32, 0);
        const auto& lane_idx = ptx::get_lane_idx();
        const uint32_t g = lane_idx / 4;
        const uint32_t t = lane_idx % 4;
        const uint32_t a_row = (lane_idx & 7) + ((lane_idx >> 3) & 1) * 8;

        while (task_idx < total_tasks) {
            const uint32_t block_q_idx = cute::get<0>(decode_task(task_idx));
            CUTE_TIE_DECL(load_schedule(task_idx, 0), q_stage_idx, q_phase, kv_start, num_kv_blocks);
            if constexpr (kNumQStages == 1) {
                if (num_kv_blocks == 0) {
                    task_idx += kNumSMs;
                    continue;
                }
            }
            full_q_barriers[q_stage_idx]->wait(q_phase);

            #pragma unroll
            for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++ kv_block_idx) {
                CUTE_TIE_DECL(get_kv_pipeline(kv_block_idx), kv_stage_idx, kv_phase);
                full_kv_barriers[kv_stage_idx]->wait(kv_phase);

                const float scale_kv_0 = ptx::ld_shared(smem_kv_scales[kv_stage_idx] + warp_idx * MMA_M + g);
                const float scale_kv_1 = ptx::ld_shared(smem_kv_scales[kv_stage_idx] + warp_idx * MMA_M + g + 8);

                sm120::SwizzleContext<kSwizzleMode> a_ctx;
                a_ctx.init(a_row + warp_idx * MMA_M, kSMEMKBytes);

                // Hoist KV A-fragments into registers once per KV tile when kQMult > 1
                // (reused across all kEffBlockQ * kNTilesPerQ MMAs). For kQMult == 1
                // (e.g. H=16), inline loads avoid extra register pressure.
                uint32_t a_frags[kQMult > 1 ? kKSteps : 1][4];
                if constexpr (kQMult > 1) {
                    #pragma unroll
                    for (uint32_t k = 0; k < kKSteps; ++ k) {
                        sm120::load_a_fragment<kSwizzleMode>(
                            a_frags[k], reinterpret_cast<char*>(smem_kv[kv_stage_idx]),
                            a_ctx, lane_idx, k, MMA_K);
                    }
                }

                #pragma unroll
                for (uint32_t qi = 0; qi < kEffBlockQ; ++ qi) {
                    const uint32_t q_row = block_q_idx * kEffBlockQ + qi;
                    float partial_0 = 0.0f, partial_1 = 0.0f;

                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTilesPerQ; ++ nt) {
                        const uint32_t n_tile = qi * kNTilesPerQ + nt;
                        float d[4] = {0, 0, 0, 0};

                        sm120::SwizzleContext<kSwizzleMode> b_ctx;
                        b_ctx.init((lane_idx & 7) + n_tile * MMA_N, kSMEMKBytes);

                        #pragma unroll
                        for (uint32_t k = 0; k < kKSteps; ++ k) {
                            if constexpr (kQMult > 1) {
                                uint32_t b_frag[2];
                                sm120::load_b_fragment_x2<kSwizzleMode>(
                                    b_frag, reinterpret_cast<char*>(smem_q[q_stage_idx]),
                                    b_ctx, lane_idx, k, MMA_K);
                                fp8_mma(d, a_frags[k], b_frag);
                            } else {
                                uint32_t a_frag[4];
                                sm120::load_a_fragment<kSwizzleMode>(
                                    a_frag, reinterpret_cast<char*>(smem_kv[kv_stage_idx]),
                                    a_ctx, lane_idx, k, MMA_K);
                                uint32_t b_frag[2];
                                sm120::load_b_fragment_x2<kSwizzleMode>(
                                    b_frag, reinterpret_cast<char*>(smem_q[q_stage_idx]),
                                    b_ctx, lane_idx, k, MMA_K);
                                fp8_mma(d, a_frag, b_frag);
                            }
                        }

                        const uint32_t h0 = nt * MMA_N + t * 2;
                        const float w0 = ptx::ld_shared(smem_weights[q_stage_idx] + qi * kNumHeads + h0);
                        const float w1 = ptx::ld_shared(smem_weights[q_stage_idx] + qi * kNumHeads + h0 + 1);
                        partial_0 += fmaxf(d[0], 0.0f) * w0 + fmaxf(d[1], 0.0f) * w1;
                        partial_1 += fmaxf(d[2], 0.0f) * w0 + fmaxf(d[3], 0.0f) * w1;
                    }

                    // 2-shfl reduction + coalesced global store
                    float v_0 = partial_0 * scale_kv_0;
                    float v_1 = partial_1 * scale_kv_1;

                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++ j) {
                        const auto& offset = static_cast<int>(1u << j);
                        v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
                        v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
                    }

                    if constexpr (kQMult > 1) {
                        // Coalesce 16 contiguous KV columns onto lanes 0..15 and issue
                        // cache-streaming stores (__stcs) so huge logits writes avoid
                        // evicting reusable K from L2 and eliminate 4x redundant writes.
                        const float v0_c = __shfl_sync(0xffffffffu, v_0, (lane_idx & 7u) * 4u);
                        const float v1_c = __shfl_sync(0xffffffffu, v_1, (lane_idx & 7u) * 4u);
                        if (lane_idx < 16u and q_row < seq_len) {
                            const float v_out = (lane_idx < 8u) ? v0_c : v1_c;
                            const uint32_t col = kv_start + kv_block_idx * BLOCK_KV + warp_idx * MMA_M + lane_idx;
                            const auto q_offset = q_row * static_cast<uint64_t>(stride_logits);
                            const auto store_cs = [](logits_dtype_t* ptr, float val) {
                                if constexpr (std::is_same_v<logits_dtype_t, float>) {
                                    __stcs(ptr, val);
                                } else {
                                    DG_STATIC_ASSERT(sizeof(logits_dtype_t) == sizeof(uint16_t),
                                                     "Unsupported logits dtype for 16-bit __stcs");
                                    const auto cast_val = static_cast<logits_dtype_t>(val);
                                    uint16_t raw_bits;
                                    memcpy(&raw_bits, &cast_val, sizeof(raw_bits));
                                    __stcs(reinterpret_cast<uint16_t*>(ptr), raw_bits);
                                }
                            };
                            if constexpr (kIsCompressedLogits) {
                                const uint32_t ks = ptx::ld_shared(smem_k_spans[q_stage_idx] + qi);
                                const uint32_t ke = ptx::ld_shared(smem_k_spans[q_stage_idx] + kEffBlockQ + qi);
                                if (ks <= col and col < ke)
                                    store_cs(logits + (q_offset + col - ks), v_out);
                            } else {
                                store_cs(logits + (q_offset + col), v_out);
                            }
                        }
                    } else {
                        const auto kv_offset = kv_start + kv_block_idx * BLOCK_KV + warp_idx * MMA_M;
                        const auto q_offset = q_row * static_cast<uint64_t>(stride_logits);
                        if constexpr (kIsCompressedLogits) {
                            if (seq_k_start[qi] <= kv_offset + g and kv_offset + g < seq_k_end[qi])
                                logits[q_offset + kv_offset + g - seq_k_start[qi]] = static_cast<logits_dtype_t>(v_0);
                            if (seq_k_start[qi] <= kv_offset + g + 8 and kv_offset + g + 8 < seq_k_end[qi])
                                logits[q_offset + kv_offset + g + 8 - seq_k_start[qi]] = static_cast<logits_dtype_t>(v_1);
                        } else {
                            logits[q_offset + kv_offset + g] = static_cast<logits_dtype_t>(v_0);
                            logits[q_offset + kv_offset + g + 8] = static_cast<logits_dtype_t>(v_1);
                        }
                    }
                }

                // Order shared-memory reads before the producer reuses this stage.
                cutlass::arch::fence_view_async_shared();
                empty_kv_barriers[kv_stage_idx]->arrive();
            }
            num_total_kv_blocks += num_kv_blocks;

            cutlass::arch::fence_view_async_shared();
            empty_q_barriers[q_stage_idx]->arrive();
            CUTE_TIE(get_next_task(), task_idx, q_iter_idx);
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_120a");
#endif
}

} // namespace deep_gemm

#pragma clang diagnostic pop
