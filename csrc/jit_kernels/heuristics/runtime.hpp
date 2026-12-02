#pragma once

#include <atomic>

#include <deep_jit/utils/lazy.hpp>

#include "../../runtime/jit.hpp"
#include "../../utils/exception.hpp"

namespace deep_gemm {

class HeuristicsRuntime {
public:
    static constexpr int kLegacyMKAlignmentForContiguousLayout = 128;

    std::atomic<bool> ignore_compile_dims{false};
    std::atomic<bool> deterministic_algorithms{false};
    std::atomic<int> block_m_multiple_of{1};
    std::atomic<int> block_n_multiple_of{1};
    std::atomic<int> mk_alignment_for_contiguous_layout{kLegacyMKAlignmentForContiguousLayout};

    void use_deterministic_algorithms(const bool enabled) {
        deterministic_algorithms.store(enabled, std::memory_order_relaxed);
    }

    bool get_deterministic_algorithms() const {
        return deterministic_algorithms.load(std::memory_order_relaxed);
    }

    void set_ignore_compile_dims(const bool& new_value) {
        ignore_compile_dims.store(new_value, std::memory_order_relaxed);
    }

    bool get_ignore_compile_dims() const {
        return ignore_compile_dims.load(std::memory_order_relaxed);
    }

    void set_block_size_multiple_of(const int& new_block_m_multiple_of, const int& new_block_n_multiple_of) {
        block_m_multiple_of.store(new_block_m_multiple_of, std::memory_order_relaxed);
        block_n_multiple_of.store(new_block_n_multiple_of, std::memory_order_relaxed);
    }

    int get_block_m_multiple_of() const {
        return block_m_multiple_of.load(std::memory_order_relaxed);
    }

    int get_block_n_multiple_of() const {
        return block_n_multiple_of.load(std::memory_order_relaxed);
    }

    void set_mk_alignment_for_contiguous_layout(const int& new_value) {
        mk_alignment_for_contiguous_layout.store(new_value, std::memory_order_relaxed);
    }

    int get_mk_alignment_for_contiguous_layout() const {
        return mk_alignment_for_contiguous_layout.load(std::memory_order_relaxed);
    }

    static int get_theoretical_mk_alignment_for_contiguous_layout(const std::optional<int>& expected_m) {
        if (jit->device.get_arch_major() != 10)
            return kLegacyMKAlignmentForContiguousLayout;

        // The newly supported UMMA_N=256 allows a fixed alignment of 256, which is friendlier to MoE cast, M-grouped, and K-grouped operators.
        // NOTES: `expected_m` is ignored, so small values may incur performance loss; use Mega MoE directly for such workloads.
        return 256;
    }
};

inline auto heuristics_runtime = deep_jit::LazyInit<HeuristicsRuntime>([](){ return std::make_shared<HeuristicsRuntime>(); });

} // namespace deep_gemm
