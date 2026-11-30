#pragma once

#include <type_traits>
#include <cute/arch/copy.hpp>

#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/epilogue_utils.cuh>
#include <deep_gemm/scheduler/k_grouped_scheduler.cuh>

#include <cute/ppu_tensor_mix.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <cute/atom/mma_traits_ppu0010.hpp>
#include <cute/atom/mma_traits_ppu0015.hpp>
#include <cute/atom/copy_traits_ppu0010_aiu.hpp>
#include <cute/atom/copy_traits_ppu0015_aiu.hpp>
#include <cute/algorithm/ppu_copy.hpp>
#include <deep_gemm/common/utils_cutlass3.cuh>

namespace deep_gemm {
using namespace cute;

// Group the contiguous 64-feature planes of each CTA operand in one AIU
// descriptor. The transposed TSM layout packs these planes into a stage.
template <uint32_t Width, uint32_t BlockWidth, uint32_t BlockK, class Element>
__device__ __forceinline__ void bf16_k_grouped_copy_planes(
        Element* destination, const Element* source, uint32_t rows,
        uint32_t feature_tile, uint32_t panel) {
    constexpr uint32_t kPlaneWidth = 64;
    static_assert(sizeof(Element) == 2);
    static_assert(Width % BlockWidth == 0 && BlockWidth % kPlaneWidth == 0);
    const auto shared_address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.LLC::128B.2d.tile.padz.swzl.b16 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
        ::
        "r"(shared_address), "l"(source), "r"(kPlaneWidth), "r"(rows), "r"(Width / kPlaneWidth),
        "r"(kPlaneWidth), "r"(BlockK), "r"(BlockWidth / kPlaneWidth),
        "l"(Width * 2LL), "l"(kPlaneWidth * 2LL),
        "r"(0), "r"(panel * BlockK), "r"(feature_tile * (BlockWidth / kPlaneWidth)), "r"(0));
}

template <class Layout, uint32_t BlockWidth, uint32_t BlockK, uint32_t Stages>
constexpr bool bf16_k_grouped_stages_pack_planes() {
    constexpr uint32_t kPlaneWidth = 64;
    constexpr uint32_t kPlaneElements = kPlaneWidth * BlockK;
    for (uint32_t stage = 0; stage < Stages; ++stage) {
        const auto stage_start = Layout{}(make_coord(0u, 0u, stage));
        for (uint32_t plane = 0; plane < BlockWidth / kPlaneWidth; ++plane) {
            const auto plane_start = Layout{}(make_coord(plane * kPlaneWidth, 0u, stage));
            if (plane_start - stage_start != plane * kPlaneElements)
                return false;
        }
    }
    return true;
}

template <class _SrcT, class _DstT, GemmType kGemmType,
          uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t WARP_M, uint32_t WARP_N,
          uint32_t BLOCK_SIZE, int kNumStages, bool kWithAccumulation,
          bool kCompactK = false, bool kSeparateC = false, bool kOneTile = false,
          uint32_t kSwizzleM = 2, bool kVirtualTail = false, bool kPackedPlanes = false>
__device__ __forceinline__ void bf16_k_grouped_gemm_impl(const KGroupedGemmArgs args) {
    static_assert(is_k_grouped_contiguous(kGemmType), "K-grouped GEMM type required");
    static_assert(kWithAccumulation, "K-grouped wgrad requires beta=1");
    static_assert(SHAPE_M > 0 and SHAPE_N > 0 and kNumGroups > 0, "M, N and groups must be positive");
    static_assert(kNumStages >= 2, "The multistage pipeline requires at least two stages");
    static_assert(BLOCK_K > 0 && 128 % BLOCK_K == 0,
                  "BLOCK_K must divide the 128-element K-group alignment");
    static_assert(!kCompactK || kGemmType == GemmType::KGroupedContiguousWithPsumLayout);
    static_assert(!kSeparateC || kCompactK);
    static_assert(!kVirtualTail || kCompactK);
    static_assert(!kPackedPlanes || (kCompactK && !kSeparateC && !kVirtualTail));
    static_assert(!kSeparateC || (SHAPE_N % 4 == 0 && BLOCK_N % 4 == 0));

    constexpr uint32_t STRIDE_CM = SHAPE_N;
    constexpr size_t STRIDE_CG = static_cast<size_t>(SHAPE_M) * SHAPE_N;

    using SrcT = typename ToCutlassType<_SrcT>::type;
    using DstT = _DstT;
    using AccT = float;
    using TileShape = cute::Shape<cute::Int<BLOCK_M>, cute::Int<BLOCK_N>, cute::Int<BLOCK_K>>;
#if __HGGC_ARCH__ == 100
    using ArchTag = cutlass::arch::PPU0010;
#else
    using ArchTag = cutlass::arch::PPU0015;
#endif
    using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, SrcT, SrcT, AccT>::type;
    using MmaShape = typename MMA_Traits<MmaInst>::Shape_MNK;
    constexpr int kInstM = get<0>(MmaShape{});
    constexpr int kInstN = get<1>(MmaShape{});
    constexpr uint32_t kInstK = get<2>(MmaShape{});
    using WarpLayout = Layout<Shape<Int<BLOCK_M / WARP_M>, Int<BLOCK_N / WARP_N>, _1>>;
    using WarpTileM = Layout<Shape<Int<kInstM>, Int<BLOCK_M / WARP_M>, Int<WARP_M / kInstM>>,
                             Stride<_1, Int<WARP_M>, Int<kInstM>>>;
    using WarpTileN = Layout<Shape<Int<kInstN>, Int<BLOCK_N / WARP_N>, Int<WARP_N / kInstN>>,
                             Stride<_1, Int<WARP_N>, Int<kInstN>>>;
    using PermutationMNK = cute::conditional_t<
        std::is_same_v<ArchTag, cutlass::arch::PPU0015> &&
        WARP_M % kInstM == 0 && WARP_N % kInstN == 0,
        Tile<WarpTileM, WarpTileN, Underscore>, Tile<Underscore, Underscore, Underscore>>;
    using TiledMma = TiledMMA<MMA_Atom<MmaInst>, WarpLayout, PermutationMNK>;
    static_assert(BLOCK_SIZE == 32 * (BLOCK_M / WARP_M) * (BLOCK_N / WARP_N));
    static_assert(BLOCK_SIZE >= 64, "Split A/B AIU copy requires at least two warps");
    using TileScheduler = KGroupedScheduler<kGemmType, SHAPE_N, BLOCK_M, BLOCK_N, kNumGroups,
                                            math::ceil_div(SHAPE_N, BLOCK_N), kSwizzleM, kCompactK, kSeparateC>;

    constexpr uint32_t kSmemASize = smem_a_size(sizeof(SrcT), kNumStages, BLOCK_M, BLOCK_K);
    extern __shared__ __align__(128) uint8_t smem_buffer[];
    SrcT* smem_a = reinterpret_cast<SrcT*>(smem_buffer);
    SrcT* smem_b = reinterpret_cast<SrcT*>(smem_buffer + kSmemASize);

    const uint32_t thread_idx = threadIdx.x;
    int warp_idx = cutlass::canonical_warp_idx_sync();

    if constexpr (kCompactK && kOneTile && kNumGroups <= 32) {
        // A zero final end can only describe an in-place no-op. CTA 0 checks
        // every entry; no CTA writes anything along this path.
        if constexpr (!kSeparateC) {
            if (args.grouped_layout[kNumGroups - 1] == 0) {
                if (blockIdx.x == 0 && thread_idx < kNumGroups)
                    DG_TRAP_ONLY_DEVICE_ASSERT(args.grouped_layout[thread_idx] == 0);
                return;
            }
        }
        // Each warp checks every expert before the first input read or output write.
        const uint32_t lane = thread_idx % 32;
        constexpr uint32_t kWarpMask = 0xffffffffu;
        const int32_t end = lane < kNumGroups ? args.grouped_layout[lane] : 0;
        const int32_t prev = __shfl_up_sync(kWarpMask, end, 1);
        const int32_t begin = lane == 0 ? 0 : prev;
        const bool invalid = lane < kNumGroups &&
                             (begin < 0 || end < begin || end > args.k_capacity);
        if (__ballot_sync(kWarpMask, invalid) != 0) {
            if (blockIdx.x == 0 && thread_idx == 0)
                DG_TRAP_ONLY_DEVICE_ASSERT(false);
            return;
        }
    } else if constexpr (kCompactK) {
        // Each CTA validates all offsets before it can read input or write output.
        for (uint32_t group = thread_idx; group < kNumGroups; group += BLOCK_SIZE) {
            const int32_t begin = group == 0 ? 0 : args.grouped_layout[group - 1];
            const int32_t end = args.grouped_layout[group];
            DG_TRAP_ONLY_DEVICE_ASSERT(begin >= 0 && end >= begin && end <= args.k_capacity);
        }
        __syncthreads();
    }

    // Both inputs are physically [K, M/N]. Use AIU's Trans=true descriptors
    // and hardware swizzle, paired with A/B's respective TSM-to-MMA layouts.
    using GemmOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        ArchTag, SrcT, true, cute::Int<BLOCK_M>, cute::Int<BLOCK_K>, false>;
    using TilerA = typename GemmOperandA::GmemTiledCopy::Tiler_MN;
    using SmemLayoutA = decltype(tile_to_shape(typename GemmOperandA::SmemLayoutAtom{},
        Shape<cute::Int<BLOCK_M>, cute::Int<BLOCK_K>, cute::Int<kNumStages>>{}));
    typename GemmOperandA::GmemTiledCopy gmem_tiled_copy_A;
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    Tensor sA = cute::make_tensor(cute::make_smem_ptr(smem_a), SmemLayoutA{});
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);
    auto stride_A = cute::make_stride(_1{}, Int<SHAPE_M>{});

    using GemmOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        ArchTag, SrcT, true, cute::Int<BLOCK_N>, cute::Int<BLOCK_K>, true>;
    using TilerB = typename GemmOperandB::GmemTiledCopy::Tiler_MN;
    using SmemLayoutB = decltype(tile_to_shape(typename GemmOperandB::SmemLayoutAtom{},
        Shape<cute::Int<BLOCK_N>, cute::Int<BLOCK_K>, cute::Int<kNumStages>>{}));
    typename GemmOperandB::GmemTiledCopy gmem_tiled_copy_B;
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
    Tensor sB = cute::make_tensor(cute::make_smem_ptr(smem_b), SmemLayoutB{});
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);
    auto stride_B = cute::make_stride(_1{}, Int<SHAPE_N>{});
    static_assert(cute::cosize_v<SmemLayoutA> * sizeof(SrcT) <= kSmemASize);
    static_assert(cute::cosize_v<SmemLayoutB> * sizeof(SrcT) <=
                  smem_b_size(sizeof(SrcT), kNumStages, BLOCK_N, BLOCK_K));

    static_assert(!kPackedPlanes || std::is_same_v<ArchTag, cutlass::arch::PPU0015>);
    static_assert(!kPackedPlanes || bf16_k_grouped_stages_pack_planes<SmemLayoutA, BLOCK_M, BLOCK_K, kNumStages>());
    static_assert(!kPackedPlanes || bf16_k_grouped_stages_pack_planes<SmemLayoutB, BLOCK_N, BLOCK_K, kNumStages>());

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

    using SmemCopyAtomA = typename GemmOperandA::SmemCopyAtom;
    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));

    using SmemCopyAtomB = typename GemmOperandB::SmemCopyAtom;
    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));

    // Initialize fixed descriptor fields once; each group supplies its K extent.
    gmem_tiled_copy_A.desc_.template init<SrcT, true, get<0>(TilerA{}), get<1>(TilerA{})>(
        nullptr, SHAPE_M, 0, stride_A);
    gmem_tiled_copy_B.desc_.template init<SrcT, true, get<0>(TilerB{}), get<1>(TilerB{})>(
        nullptr, SHAPE_N, 0, stride_B);

    auto blk_mn_shape = Shape<Int<BLOCK_M>, Int<BLOCK_N>>{};
    Tensor cC = make_identity_tensor(blk_mn_shape);
    Tensor tCcC = thr_mma.partition_C(cC);
    CUTE_STATIC_ASSERT_V(size(tCcC) == size(accum));

    const auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    const auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);
    CUTE_STATIC_ASSERT_V(K_BLOCK_MAX > Int<1>{});
    CUTE_STATIC_ASSERT_V(size<2>(tCrA_copy_view) == size<2>(tCrB_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) % size<2>(tCrA_copy_view) == Int<0>{});

    // Block scheduler, following fused_moe_gemm.cuh.
    uint32_t curr_group_idx, m_block_idx, n_block_idx;
    TileScheduler scheduler(args.grouped_layout, SHAPE_M);
    if (!scheduler.fetch_next_work(curr_group_idx, m_block_idx, n_block_idx))
        return;
    do {
        const uint32_t group_k = scheduler.current_shape_k;
        const uint32_t c_row_base = m_block_idx * BLOCK_M;
        const uint32_t num_valid_rows = SHAPE_M % BLOCK_M == 0
            ? BLOCK_M : min(BLOCK_M, SHAPE_M - c_row_base);
        const uint32_t blk_n_offset = n_block_idx * BLOCK_N;
        const size_t group_offset = static_cast<size_t>(curr_group_idx) * STRIDE_CG;
        DstT* c_group = reinterpret_cast<DstT*>(args.c_ptr) + group_offset;
        const DstT* source_c = kSeparateC
            ? reinterpret_cast<const DstT*>(args.source_c_ptr) + group_offset : c_group;

        if constexpr (kSeparateC) {
            if (group_k == 0) {
                static_assert(std::is_same_v<DstT, float>);
                const auto dst = reinterpret_cast<uintptr_t>(c_group);
                const auto src = reinterpret_cast<uintptr_t>(source_c);
                const uint32_t valid_cols = SHAPE_N % BLOCK_N == 0
                    ? BLOCK_N : min(BLOCK_N, SHAPE_N - blk_n_offset);
                if (((dst | src) & 15) == 0) {
                    constexpr uint32_t tile_vectors = BLOCK_N / 4;
                    for (uint32_t index = thread_idx; index < num_valid_rows * tile_vectors; index += BLOCK_SIZE) {
                        const uint32_t col = index % tile_vectors;
                        if (col < valid_cols / 4) {
                            const size_t offset = static_cast<size_t>(c_row_base + index / tile_vectors) *
                                                  (STRIDE_CM / 4) + blk_n_offset / 4 + col;
                            reinterpret_cast<uint4*>(dst)[offset] = reinterpret_cast<const uint4*>(src)[offset];
                        }
                    }
                } else {
                    for (uint32_t index = thread_idx; index < num_valid_rows * BLOCK_N; index += BLOCK_SIZE) {
                        const uint32_t col = index % BLOCK_N;
                        if (col < valid_cols) {
                            const size_t offset = static_cast<size_t>(c_row_base + index / BLOCK_N) *
                                                  STRIDE_CM + blk_n_offset + col;
                            reinterpret_cast<uint32_t*>(dst)[offset] = reinterpret_cast<const uint32_t*>(src)[offset];
                        }
                    }
                }
                continue;
            }
        }

        // Bind A/B to the current group's base and current M/N tile.
        auto blk_coord_mnkl = make_coord(m_block_idx, n_block_idx, _, _1{});
        const uint32_t k_begin = scheduler.current_k_start;
        constexpr bool kUseAOrigin = kCompactK && SHAPE_M % 64 != 0;
        constexpr bool kUseBOrigin = kCompactK && SHAPE_N % 64 != 0;
        // Eight rows preserve 128-byte base alignment for every supported width.
        const uint32_t a_origin = kUseAOrigin ? k_begin % 8 : 0;
        const uint32_t b_origin = kUseBOrigin ? k_begin % 8 : 0;
        gmem_tiled_copy_A.desc_.dim_h = a_origin + group_k;
        gmem_tiled_copy_B.desc_.dim_h = b_origin + group_k;
        const SrcT* gmem_a = reinterpret_cast<const SrcT*>(args.a_ptr) +
                            static_cast<size_t>(k_begin - a_origin) * SHAPE_M;
        const SrcT* gmem_b = reinterpret_cast<const SrcT*>(args.b_ptr) +
                            static_cast<size_t>(k_begin - b_origin) * SHAPE_N;
        auto shape_A = cute::make_shape(Int<SHAPE_M>{}, group_k);
        Tensor mA_mk = cute::make_tensor(cute::make_gmem_ptr(gmem_a), shape_A, stride_A);
        const auto mix_a = [&] {
            auto base = cute::make_mix_tensor_like(mA_mk);
            if constexpr (kUseAOrigin)
                return cute::domain_offset(make_coord(Int<0>{}, a_origin), base);
            else
                return base;
        }();
        Tensor gA = cute::local_tile(mix_a, TileShape{}, take<0,3>(blk_coord_mnkl), Step<_1,X,_1>{});
        Tensor tAgA = gmem_thr_copy_A.partition_S(gA);
        auto shape_B = cute::make_shape(Int<SHAPE_N>{}, group_k);
        Tensor mB_nk = cute::make_tensor(cute::make_gmem_ptr(gmem_b), shape_B, stride_B);
        const auto mix_b = [&] {
            auto base = cute::make_mix_tensor_like(mB_nk);
            if constexpr (kUseBOrigin)
                return cute::domain_offset(make_coord(Int<0>{}, b_origin), base);
            else
                return base;
        }();
        Tensor gB = cute::local_tile(mix_b, TileShape{}, take<0,3>(blk_coord_mnkl), Step<X,_1,_1>{});
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB);

        auto issue_panel = [&](auto panel, auto stage) {
            if constexpr (kPackedPlanes) {
                if (warp_idx == 0) {
                    bf16_k_grouped_copy_planes<SHAPE_M, BLOCK_M, BLOCK_K>(
                        cute::raw_pointer_cast(sA(_,_,stage).data()), gmem_a,
                        group_k, m_block_idx, panel);
                    bf16_k_grouped_copy_planes<SHAPE_N, BLOCK_N, BLOCK_K>(
                        cute::raw_pointer_cast(sB(_,_,stage).data()), gmem_b,
                        group_k, n_block_idx, panel);
                }
            } else {
                copy_aiu<false>(
                    gmem_tiled_copy_A, tAgA(_,_,_,panel), tAsA(_,_,_,stage),
                    gmem_tiled_copy_B, tBgB(_,_,_,panel), tBsB(_,_,_,stage), warp_idx);
            }
        };

        auto multiply_k_block = [&](auto k_block, auto masked, uint32_t valid_atoms) {
            CUTLASS_PRAGMA_UNROLL
            for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; ++k_loop) {
                const auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
                if (!decltype(masked)::value || atom_idx < valid_atoms)
                    cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accum);
            }
        };
        if (kCompactK && group_k <= BLOCK_K) {
            // A single panel is enough for short groups. The AIU zero-fills the
            // partial final fragment, and no other groups or panels are read.
            copy_aiu<false>(
                gmem_tiled_copy_A, tAgA(_,_,_,Int<0>{}), tAsA(_,_,_,Int<0>{}),
                gmem_tiled_copy_B, tBgB(_,_,_,Int<0>{}), tBsB(_,_,_,Int<0>{}), warp_idx);
            cp_async_fence();
            cp_async_wait<0>();
            __syncthreads();
            clear(accum);
            const uint32_t valid_atoms = math::ceil_div(group_k, kInstK);
            for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
                if (k_block * K_ATOM_PER_COPY < valid_atoms) {
                    copy(smem_tiled_copy_A, tCsA(_,_,k_block,Int<0>{}), tCrA_copy_view(_,_,k_block));
                    copy(smem_tiled_copy_B, tCsB(_,_,k_block,Int<0>{}), tCrB_copy_view(_,_,k_block));
                    multiply_k_block(k_block, std::true_type{}, valid_atoms);
                }
            });
        } else {
            // Prologue: actlize multistage reserves one stage for the first refill.
            int k_tile_iter = 0;
            int k_tile_count = kCompactK ? math::ceil_div(group_k, BLOCK_K) : group_k / BLOCK_K;
            if constexpr (kVirtualTail) {
                // Keep the padded MMA order while AIU zero-fill supplies the extra rows in TSM.
                // Both input descriptors still end at this expert's real last row.
                k_tile_count = math::ceil_div(group_k, 128u) * (128 / BLOCK_K);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int k_pipe = 0; k_pipe < kNumStages - 1; ++k_pipe) {
                if (k_tile_count > 0) {
                    issue_panel(k_tile_iter, k_pipe);
                    ++k_tile_iter;
                }
                cp_async_fence();
                --k_tile_count;
            }
            clear(accum);

            // Mainloop: actlize ppu_mma_multistage.hpp, S-1 prologue and k_block=0 refill.
            int smem_pipe_read = 0;
            int smem_pipe_write = kNumStages - 1;
            Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
            Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

            cp_async_wait<kNumStages-2>();
            __syncthreads();
            copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
            copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));

            // Peel the first K tile as in actlize so the zero accumulator can
            // become overwrite MMA instructions instead of explicit register clears.
            auto compute_k_tile = [&](auto masked, uint32_t valid_atoms) {
                for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
                    if (k_block == K_BLOCK_MAX - 1) {
                        tCsA_p = tCsA(_,_,_,smem_pipe_read);
                        tCsB_p = tCsB(_,_,_,smem_pipe_read);
                        cp_async_wait<kNumStages-2>();
                        __syncthreads();
                    }

                    // Refill the free stage before consuming the current register fragment.
                    if (k_block == 0) {
                        if (k_tile_count > 0) {
                            issue_panel(k_tile_iter, smem_pipe_write);
                        }
                        cp_async_fence();
                        // Prefetch old C while the remaining K tiles are computed.
                        constexpr uint32_t kPrefetchElements = 128 / sizeof(DstT);
                        constexpr uint32_t kPrefetchColumns = (BLOCK_N + kPrefetchElements - 1) / kPrefetchElements;
                        if (k_tile_count == 0) {
                            for (uint32_t index = thread_idx; index < BLOCK_M * kPrefetchColumns; index += BLOCK_SIZE) {
                                const uint32_t row = index / kPrefetchColumns;
                                const uint32_t col = (index % kPrefetchColumns) * kPrefetchElements;
                                if (row < num_valid_rows && col < SHAPE_N - blk_n_offset) {
                                    const auto offset = static_cast<size_t>(c_row_base + row) * STRIDE_CM + blk_n_offset + col;
                                    cute::prefetch(source_c + offset);
                                }
                            }
                        }
                        --k_tile_count;
                        ++k_tile_iter;
                        smem_pipe_write = smem_pipe_read;
                        ++smem_pipe_read;
                        smem_pipe_read = (smem_pipe_read == kNumStages) ? 0 : smem_pipe_read;
                    }

                    // actlize AIU_BEFORE_TSMLD=true for a 256x256 CTA tile.
                    // Prefetch the next register fragment, then consume this one.
                    const auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
                    copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
                    copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
                    multiply_k_block(k_block, masked, valid_atoms);
                });
            };
            const uint32_t tail = kCompactK && !kVirtualTail ? group_k % BLOCK_K : 0;
            // The compact multistage path starts with a full tile. Leave a
            // partial last tile for a specialization with predicated MMAs.
            compute_k_tile(std::false_type{}, 0);
            CUTLASS_PRAGMA_NO_UNROLL
            while (k_tile_count > -(kNumStages - 1) + (tail != 0)) {
                compute_k_tile(std::false_type{}, 0);
            }
            if constexpr (kCompactK) {
                if (tail != 0)
                    compute_k_tile(std::true_type{}, math::ceil_div(tail, kInstK));
            }
            cp_async_wait<0>();
        }
        if constexpr (!kOneTile)
            __syncthreads();

        // Epilogue: reuse fused MoE's no-TSM store with FP32 beta=1.
        using TCcC = decltype(tCcC);
        if constexpr (cute::is_same_v<AccT, float> && cute::is_same_v<DstT, float> &&
                      SHAPE_N % 4 == 0 && size<0,2>(TCcC{}) == 2) {
            // A partial output shape can still contain complete vectorizable CTAs.
            // Compile-time divisibility keeps the existing full-shape path unchanged.
            if ((SHAPE_M % BLOCK_M == 0 || num_valid_rows == BLOCK_M) &&
                (SHAPE_N % BLOCK_N == 0 || SHAPE_N - blk_n_offset >= BLOCK_N) &&
                ((reinterpret_cast<uintptr_t>(c_group) | reinterpret_cast<uintptr_t>(source_c)) & 15) == 0) {
                epilogue_no_tsm_float4<SHAPE_N, kSeparateC>(
                    accum, tCcC, c_group, c_row_base, blk_n_offset, source_c);
            } else {
                epilogue_no_tsm<AccT, DstT, SHAPE_N, BLOCK_N, STRIDE_CM, kWithAccumulation, false, kSeparateC>(
                    accum, tCcC, c_group, c_row_base, num_valid_rows, blk_n_offset, source_c);
            }
        } else {
            epilogue_no_tsm<AccT, DstT, SHAPE_N, BLOCK_N, STRIDE_CM, kWithAccumulation, false, kSeparateC>(
                accum, tCcC, c_group, c_row_base, num_valid_rows, blk_n_offset, source_c);
        }
    } while (!kOneTile && scheduler.fetch_next_work(curr_group_idx, m_block_idx, n_block_idx));
}

template <class _SrcT, class _DstT, GemmType kGemmType,
          uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t WARP_M, uint32_t WARP_N,
          uint32_t BLOCK_SIZE, int kNumStages, bool kWithAccumulation>
__global__ void __launch_bounds__(BLOCK_SIZE, 1)
bf16_k_grouped_gemm_kernel(const KGroupedGemmArgs args) {
    bf16_k_grouped_gemm_impl<_SrcT, _DstT, kGemmType, SHAPE_M, SHAPE_N, kNumGroups,
                             BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_SIZE, kNumStages, kWithAccumulation>(args);
}

}  // namespace deep_gemm
