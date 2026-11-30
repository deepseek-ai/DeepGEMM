#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../../utils/utils.hpp"
#include <deep_gemm/common/k_grouped_bf16_zero_args.cuh>

namespace deep_gemm {

class KGroupedBf16ZeroRuntime final : public LaunchRuntime<KGroupedBf16ZeroRuntime> {
public:
    struct Args {
        bool copy;
        bool vector_copy;
        bool single_warp_layout;
        LaunchArgs launch_args;
        KGroupedBf16ZeroArgs kernel_params;
    };

    static constexpr int kBlockSize = 128;

    static auto compile_key(const Args& args) {
        return std::make_tuple(args.copy, args.vector_copy, args.single_warp_layout);
    }

    static std::string generate_impl(const Args& args) {
        if (!args.copy) {
            return R"(
#include <deep_gemm/common/exception.cuh>
extern "C" __global__ void bf16_k_grouped_zero(const int32_t* ends, int64_t groups) {
    const int64_t group = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group < groups)
        DG_TRAP_ONLY_DEVICE_ASSERT(ends[group] == 0);
}
)";
        }
        return fmt::format(
            R"(
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/k_grouped_bf16_zero_args.cuh>

namespace deep_gemm {{

constexpr bool kVectorCopy = {};
constexpr bool kSingleWarpLayout = {};
constexpr int kThreads = {};

extern "C"
__global__ void __launch_bounds__(kThreads, 1)
bf16_k_grouped_zero(const KGroupedBf16ZeroArgs args) {{
    const uint32_t lane = threadIdx.x & 31;
    bool valid = true;
    if constexpr (kSingleWarpLayout) {{
        if (lane < static_cast<uint32_t>(args.groups))
            valid = args.ends[lane] == 0;
    }} else {{
        for (uint32_t i = lane; i < static_cast<uint32_t>(args.groups); i += 32)
            valid = valid && args.ends[i] == 0;
    }}

    // Every copying warp checks all experts before its first store.
    if (__ballot_sync(0xffffffffu, !valid) != 0) {{
        if (lane == 0)
            DG_TRAP_ONLY_DEVICE_ASSERT(false);
        return;
    }}
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kThreads;
    if constexpr (kVectorCopy) {{
        const auto* source = static_cast<const uint4*>(args.c);
        auto* destination = static_cast<uint4*>(args.d);
        for (uint64_t i = begin; i < args.count / 4; i += stride)
            destination[i] = source[i];
    }} else {{
        const auto* source = static_cast<const uint32_t*>(args.c);
        auto* destination = static_cast<uint32_t*>(args.d);
        for (uint64_t i = begin; i < args.count; i += stride)
            destination[i] = source[i];
    }}
}}

}}  // namespace deep_gemm
)",
            args.vector_copy, args.single_warp_layout, kBlockSize);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        if (args.copy)
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
        else
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params.ends,
                                                int64_t(args.kernel_params.groups)));
    }
};

static void launch_k_grouped_bf16_zero(
    const torch::Tensor& layout, const torch::Tensor& c_tensor, const torch::Tensor& d_tensor) {
    static const std::string kernel_name = "bf16_k_grouped_zero";
    const auto c = c_tensor.data_ptr();
    const auto d = d_tensor.data_ptr();
    const uint64_t count = d_tensor.numel();
    const bool copy = c != d && count != 0;
    const bool vector_copy = copy && count % 4 == 0 &&
        ((reinterpret_cast<uintptr_t>(c) | reinterpret_cast<uintptr_t>(d)) & 15) == 0;
    const uint64_t work = vector_copy ? count / 4 : count;
    constexpr int threads = KGroupedBf16ZeroRuntime::kBlockSize;
    const auto blocks = copy
        ? std::min<uint64_t>(2 * get_num_sms(), (work - 1) / threads + 1)
        : ceil_div<int64_t>(layout.numel(), threads);
    const KGroupedBf16ZeroRuntime::Args args{
        .copy = copy,
        .vector_copy = vector_copy,
        .single_warp_layout = copy && layout.numel() <= 32,
        .launch_args = {dim3(blocks), dim3(threads), 0},
        .kernel_params = {layout.data_ptr<int32_t>(), c, d, count,
                          static_cast<int32_t>(layout.numel())},
    };
    const auto runtime = compiler->build_cached<KGroupedBf16ZeroRuntime>(kernel_name, args);
    KGroupedBf16ZeroRuntime::launch(runtime, args);
}

}  // namespace deep_gemm
