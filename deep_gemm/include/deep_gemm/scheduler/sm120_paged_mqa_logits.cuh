#pragma once

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::sched {

// With two atoms per request (next_n of 3 or 4), the metadata kernel can put the two atoms of a KV split next to each
// other. An SM then loads the split once and scores all tokens of the request with it. The metadata kernel sets this
// mark in the KV index of SM entries 0..kNumSMs-1 (leaving sentinel row kNumSMs unmarked), and the main kernel follows it.
static constexpr uint32_t kSM120PagedMQAJoinedMark = 1u << 31;

template <uint32_t kAlignedBatchSize, uint32_t SPLIT_KV, uint32_t kNumSMs, bool kIsVarlen = false>
CUTLASS_GLOBAL __launch_bounds__(32, 1)
void sm120_paged_mqa_logits_metadata(const uint32_t batch_size, const uint32_t next_n, const bool is_context_lens_2d,
                                    const uint32_t num_next_n_atoms,
                                    const uint32_t* context_lens, const uint32_t* indices,
                                    uint32_t* schedule_metadata) {
    DG_STATIC_ASSERT(kAlignedBatchSize % 32 == 0, "Invalid aligned batch size");
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    extern __shared__ uint32_t smem_buffer[];
    const auto prefix_sum = smem_buffer;
    const auto get_varlen_atom_token_start = [&]() { return prefix_sum + kAlignedBatchSize; };
    const auto get_varlen_atom_context_len = [&]() { return prefix_sum + kAlignedBatchSize * 2; };
    const auto get_varlen_num_atoms_shared = [&]() { return prefix_sum + kAlignedBatchSize * 3; };
    uint32_t num_items;

    if constexpr (kIsVarlen) {
        const auto varlen_atom_token_start = get_varlen_atom_token_start();
        const auto varlen_atom_context_len = get_varlen_atom_context_len();
        const auto varlen_num_atoms_shared = get_varlen_num_atoms_shared();
        if (lane_idx == 0) {
            uint32_t t = 0, atom_count = 0;
            while (t < batch_size) {
                varlen_atom_token_start[atom_count] = t;
                const bool is_paired = (t + 1 < batch_size and indices[t] == indices[t + 1]);
                varlen_atom_context_len[atom_count] = is_paired ? context_lens[t + 1] : context_lens[t];
                t += is_paired ? 2 : 1;
                ++ atom_count;
            }
            *varlen_num_atoms_shared = atom_count;
        }
        __syncwarp();
        num_items = *varlen_num_atoms_shared;
    } else {
        num_items = batch_size;
    }

    // Compute num_segs and prefix sum
    uint32_t sum = 0;
    #pragma unroll 16
    for (uint32_t k = 0; k < kAlignedBatchSize / 32; ++ k) {
        const uint32_t q_idx = k * 32 + lane_idx;
        uint32_t context_len;
        if constexpr (kIsVarlen) {
            const auto varlen_atom_context_len = get_varlen_atom_context_len();
            context_len = (q_idx < num_items ? varlen_atom_context_len[q_idx] : 0);
        } else {
            const uint32_t lens_idx = (is_context_lens_2d ? q_idx * next_n + next_n - 1 : q_idx);
            context_len = (q_idx < batch_size ? context_lens[lens_idx] : 0);
        }
        uint32_t x = math::ceil_div(context_len, SPLIT_KV);
        #pragma unroll
        for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffff, x, offset);
            x += (lane_idx >= offset ? y : 0);
        }
        x += sum;
        prefix_sum[k * 32 + lane_idx] = x;
        sum = __shfl_sync(0xffffffff, x, 31);
    }
    __syncwarp();

    // SM work distribution
    if constexpr (kIsVarlen) {
        const auto varlen_atom_token_start = get_varlen_atom_token_start();
        const uint32_t total = sum;
        const uint32_t q = total / kNumSMs, r = total % kNumSMs;
        // NOTES: reversed allocation — first (kNumSMs - r) SMs get `q` segments, last `r` get `q + 1`.
        // Empty SMs (when total < kNumSMs) land on atom_idx == 0, keeping `refresh_num_kv_and_advance` in-bounds.
        const uint32_t pivot = kNumSMs - r;
        for (uint32_t sm_idx = lane_idx; sm_idx <= kNumSMs; sm_idx += 32) {
            uint32_t seg_starts = sm_idx * q + (sm_idx > pivot ? sm_idx - pivot : 0);
            uint32_t lo = 0, hi = num_items;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2;
                const bool pred = prefix_sum[mid] <= seg_starts;
                lo = pred ? mid + 1 : lo;
                hi = pred ? hi : mid;
            }
            const uint32_t atom_idx = lo;
            const uint32_t kv_split_idx = (atom_idx == 0 ? seg_starts : seg_starts - prefix_sum[atom_idx - 1]);
            const uint32_t q_atom_idx = (atom_idx < num_items ? varlen_atom_token_start[atom_idx] : batch_size);
            __syncwarp();

            schedule_metadata[sm_idx * 2] = q_atom_idx;
            schedule_metadata[sm_idx * 2 + 1] = kv_split_idx;
        }
    } else {
        // The host passes the exact atom count used by the SM120 device kernel;
        // keeping metadata and device atomization identical avoids stepping past
        // context_lens when next_n changes.
        const uint32_t total = sum * num_next_n_atoms;
        if (total == 0) {
            // Emit only one-past-the-end sentinels. Besides avoiding the
            // prefix_sum[batch_size] OOB, this prevents a final SM from
            // executing a synthetic zero-KV task.
            for (uint32_t sm_idx = lane_idx; sm_idx <= kNumSMs; sm_idx += 32) {
                schedule_metadata[sm_idx * 2] = batch_size * num_next_n_atoms;
                schedule_metadata[sm_idx * 2 + 1] = 0;
            }
            return;
        }
        const uint32_t q = total / kNumSMs, r = total % kNumSMs;
        const uint32_t pivot = kNumSMs - r;

        // Joining the atoms pays if every SM has enough segments (q >= 48; fewer was up to 12% slower
        // on cold KV) and does not reload queries too often (the next request's queries load only after
        // the current one finishes). Require every SM to touch at most q / 10 + 1 non-empty requests.
        bool is_joined = num_next_n_atoms == 2 and q >= 48;
        if (is_joined) {
            const uint32_t max_reqs = q / 10 + 1;
            const auto find_req = [&](const uint32_t target, uint32_t lo, const bool inclusive) {
                uint32_t hi = batch_size;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) / 2;
                    const uint32_t val = prefix_sum[mid] * num_next_n_atoms;
                    const bool pred = inclusive ? (val <= target) : (val < target);
                    lo = pred ? mid + 1 : lo;
                    hi = pred ? hi : mid;
                }
                return lo;
            };
            for (uint32_t sm_idx = lane_idx; sm_idx < kNumSMs and is_joined; sm_idx += 32) {
                const uint32_t seg_start = sm_idx * q + (sm_idx > pivot ? sm_idx - pivot : 0);
                const uint32_t seg_end = seg_start + q + (sm_idx >= pivot ? 1u : 0u);
                const uint32_t first_req = find_req(seg_start, 0, true);
                const uint32_t last_req = find_req(seg_end, first_req, false);
                if (last_req - first_req >= max_reqs) {
                    uint32_t non_empty = 0;
                    uint32_t prev = first_req == 0 ? 0 : prefix_sum[first_req - 1];
                    for (uint32_t i = first_req; i <= last_req; ++ i) {
                        const uint32_t cur = prefix_sum[i];
                        if (cur > prev) {
                            prev = cur;
                            if (++ non_empty > max_reqs) {
                                is_joined = false;
                                break;
                            }
                        }
                    }
                }
            }
            is_joined = __all_sync(0xffffffff, is_joined);
        }

        for (uint32_t sm_idx = lane_idx; sm_idx < kNumSMs; sm_idx += 32) {
            uint32_t seg_starts = sm_idx * q + (sm_idx > pivot ? sm_idx - pivot : 0);
            uint32_t lo = 0, hi = batch_size;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2;
                const bool pred = prefix_sum[mid] * num_next_n_atoms <= seg_starts;
                lo = pred ? mid + 1 : lo;
                hi = pred ? hi : mid;
            }
            // lo == batch_size when every context length is zero. Clamp before
            // reading prefix_sum[q_idx]; the scheduler constructor separately
            // guards empty ranges, so these entries produce no device work.
            const uint32_t q_idx = min(lo, batch_size - 1);
            const uint32_t offset_in_q = (q_idx == 0 ? seg_starts : seg_starts - prefix_sum[q_idx - 1] * num_next_n_atoms);
            const uint32_t num_segs_q = (q_idx == 0 ? prefix_sum[0] : prefix_sum[q_idx] - prefix_sum[q_idx - 1]);
            uint32_t atom_idx, kv_split_idx;
            if (is_joined) {
                atom_idx = offset_in_q % 2;
                kv_split_idx = (offset_in_q / 2) | kSM120PagedMQAJoinedMark;
            } else {
                atom_idx = num_segs_q > 0 ? offset_in_q / num_segs_q : 0;
                kv_split_idx = num_segs_q > 0 ? offset_in_q % num_segs_q : 0;
            }
            const uint32_t q_atom_idx = q_idx * num_next_n_atoms + atom_idx;
            __syncwarp();

            schedule_metadata[sm_idx * 2] = q_atom_idx;
            schedule_metadata[sm_idx * 2 + 1] = kv_split_idx;
        }
        if (lane_idx == 0) {
            schedule_metadata[kNumSMs * 2] = batch_size * num_next_n_atoms;
            schedule_metadata[kNumSMs * 2 + 1] = 0;
        }
    }
}

// Conditional storage for varlen indices pointer (EBO: zero cost when unused)
template <bool kHasIndices>
struct SM120IndicesStorage {
    const uint32_t* indices;
};

template <>
struct SM120IndicesStorage<false> {};

template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t BLOCK_KV, uint32_t kNumBlocksPerSplit,
          uint32_t kNumNextNAtoms>
struct SM120PagedMQALogitsScheduler : SM120IndicesStorage<kIsVarlen> {
    const uint32_t* context_lens;
    uint32_t batch_size;

    uint32_t current_q_atom_idx, current_kv_idx;
    uint32_t end_q_atom_idx, end_kv_idx;
    uint32_t current_num_kv;
    uint32_t current_advance;
    uint32_t last_advance;

    // Whether the two atoms of a KV split follow each other, see `kSM120PagedMQAJoinedMark`
    static constexpr bool kCanJoin = not kIsVarlen and kNumNextNAtoms == 2;
    bool is_joined;

    CUTLASS_DEVICE static uint32_t atom_to_token_idx(const uint32_t& q_atom_idx) {
        if constexpr (kIsVarlen) {
            return q_atom_idx;
        } else {
            static constexpr bool kPadOddN = (not kIsVarlen) and (kNextN % 2 == 1) and (kNextN >= 3);
            static constexpr uint32_t kNextNAtom = (kIsVarlen or kNextN >= 2) ? 2 : 1;
            if constexpr (kPadOddN) {
                return q_atom_idx / kNumNextNAtoms * kNextN + q_atom_idx % kNumNextNAtoms * kNextNAtom;
            } else {
                return q_atom_idx * kNextNAtom;
            }
        }
    }

    CUTLASS_DEVICE static uint32_t atom_to_block_table_row(const uint32_t& q_atom_idx) {
        if constexpr (kIsVarlen) {
            return q_atom_idx;
        } else {
            return q_atom_idx / kNumNextNAtoms;
        }
    }

    CUTLASS_DEVICE uint32_t get_last_advance() const {
        return last_advance;
    }

    // NOTES: varlen path reuses a single `is_paired` check to derive both `current_advance`
    // and `current_num_kv`, so `indices` is read only once per atom boundary.
    CUTLASS_DEVICE void refresh_num_kv_and_advance(const uint32_t& q_atom_idx) {
        if constexpr (kIsVarlen) {
            const bool is_paired = (q_atom_idx + 1 < batch_size and
                                    this->indices[q_atom_idx] == this->indices[q_atom_idx + 1]);
            current_advance = is_paired ? 2 : 1;
            const uint32_t ctx_len = is_paired ? context_lens[q_atom_idx + 1] : context_lens[q_atom_idx];
            current_num_kv = math::ceil_div(ctx_len, BLOCK_KV);
        } else {
            current_advance = 1;
            const uint32_t q_idx = q_atom_idx / kNumNextNAtoms;
            const auto lens_idx = (kIsContextLens2D ? q_idx * kNextN + kNextN - 1 : q_idx);
            current_num_kv = math::ceil_div(context_lens[lens_idx], BLOCK_KV);
        }
    }

    CUTLASS_DEVICE explicit SM120PagedMQALogitsScheduler(const uint32_t& sm_idx, const uint32_t& batch_size,
                                                        const uint32_t* context_lens,
                                                        const uint32_t* schedule_meta, const uint32_t* indices) {
        this->context_lens = context_lens;
        this->batch_size = batch_size;
        if constexpr (kIsVarlen) {
            this->indices = indices;
        }

        const auto current_pack = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx];
        const auto end_pack = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx + 1];
        if constexpr (kCanJoin) {
            is_joined = (current_pack.y & kSM120PagedMQAJoinedMark) != 0;
            current_q_atom_idx = current_pack.x;
            current_kv_idx = (current_pack.y & ~kSM120PagedMQAJoinedMark) * kNumBlocksPerSplit;
            end_q_atom_idx = end_pack.x;
            end_kv_idx = (end_pack.y & ~kSM120PagedMQAJoinedMark) * kNumBlocksPerSplit;
        } else {
            is_joined = false;
            current_q_atom_idx = current_pack.x, current_kv_idx = current_pack.y * kNumBlocksPerSplit;
            end_q_atom_idx = end_pack.x, end_kv_idx = end_pack.y * kNumBlocksPerSplit;
        }

        // Empty metadata ranges may carry the one-past-the-end sentinel (notably
        // all-zero varlen context lengths). Do not dereference context_lens or
        // indices until this SM actually owns a task.
        current_advance = 1;
        current_num_kv = 0;
        last_advance = 1;
        if (is_joined ? (not at_joined_end()) : exist_q_atom_idx(current_q_atom_idx))
            refresh_num_kv_and_advance(current_q_atom_idx);
    }

    // Whether num_kv should be refreshed after advancing to q_atom_idx.
    // Varlen: always refresh (each atom may have a different context_len).
    // Non-varlen: only at atom-group boundaries (atoms within a group share context_len).
    CUTLASS_DEVICE bool should_refresh_num_kv(const uint32_t& q_atom_idx) const {
        if constexpr (kIsVarlen) {
            return true;
        } else {
            return q_atom_idx % kNumNextNAtoms == 0;
        }
    }

    CUTLASS_DEVICE bool fetch_next_task(uint32_t &q_atom_idx, uint32_t &kv_idx, uint32_t &num_kv) {
        // A zero-context request has no KV task. Metadata naturally assigns it
        // zero work, but traversal can still cross it between two non-empty
        // requests; skip all of its atoms before exposing a task to the kernel.
        while (current_num_kv == 0 and
               not (current_q_atom_idx == end_q_atom_idx and current_kv_idx == end_kv_idx)) {
            current_kv_idx = 0;
            current_q_atom_idx += current_advance;
            if (should_refresh_num_kv(current_q_atom_idx) and exist_q_atom_idx(current_q_atom_idx))
                refresh_num_kv_and_advance(current_q_atom_idx);
        }

        q_atom_idx = current_q_atom_idx;
        kv_idx = current_kv_idx;
        num_kv = current_num_kv;
        last_advance = current_advance;

        if (current_q_atom_idx == end_q_atom_idx and current_kv_idx == end_kv_idx)
            return false;

        current_kv_idx += kNumBlocksPerSplit;
        if (current_kv_idx >= current_num_kv) {
            current_kv_idx = 0;
            current_q_atom_idx += current_advance;
            if (should_refresh_num_kv(current_q_atom_idx) and exist_q_atom_idx(current_q_atom_idx)) {
                refresh_num_kv_and_advance(current_q_atom_idx);
            }
        }
        return true;
    }

    CUTLASS_DEVICE bool exist_q_atom_idx(const uint32_t& q_atom_idx) const {
        return q_atom_idx < end_q_atom_idx or (q_atom_idx == end_q_atom_idx and 0 < end_kv_idx);
    }

    CUTLASS_DEVICE bool at_joined_end() const {
        // Joined order is lexicographic on (request_idx, kv_idx, atom_idx)
        const uint32_t cur_req = current_q_atom_idx / 2, end_req = end_q_atom_idx / 2;
        if (cur_req != end_req)
            return cur_req > end_req;
        if (current_kv_idx != end_kv_idx)
            return current_kv_idx > end_kv_idx;
        return (current_q_atom_idx & 1u) >= (end_q_atom_idx & 1u);
    }

    CUTLASS_DEVICE bool fetch_next_joined_task(uint32_t& q_atom_idx, uint32_t& kv_idx, uint32_t& num_kv,
                                               uint32_t& atom_start, uint32_t& atom_end) {
        while (current_num_kv == 0 and not at_joined_end()) {
            current_kv_idx = 0;
            current_q_atom_idx += 2u - (current_q_atom_idx & 1u);
            if (not at_joined_end())
                refresh_num_kv_and_advance(current_q_atom_idx);
        }

        if (at_joined_end())
            return false;

        atom_start = current_q_atom_idx & 1u;
        q_atom_idx = current_q_atom_idx - atom_start;
        kv_idx = current_kv_idx;
        num_kv = current_num_kv;

        if (atom_start == 0 and q_atom_idx + 1 == end_q_atom_idx and current_kv_idx == end_kv_idx) {
            // The range ends between the two atoms of this KV split
            atom_end = 1;
            current_q_atom_idx = end_q_atom_idx;
            return true;
        }

        atom_end = 2;
        current_q_atom_idx = q_atom_idx;
        current_kv_idx += kNumBlocksPerSplit;
        if (current_kv_idx >= current_num_kv) {
            current_kv_idx = 0;
            current_q_atom_idx += 2;
            if (not at_joined_end())
                refresh_num_kv_and_advance(current_q_atom_idx);
        }
        return true;
    }
};

} // namespace deep_gemm::sched
