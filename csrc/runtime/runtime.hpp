#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <torch/python.h>

#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/lazy.hpp>

#include "../utils/exception.hpp"
#include "jit.hpp"
#include "locality_domain.hpp"

namespace deep_gemm {

class Runtime {
public:
    std::atomic<int> num_sms{0}, tc_util{0};

    // cuBLASLt utils
    // cuBLAS will select worse heuristics when workspace > 16 MiB with shape, e.g. m=128, n=7168, k=16384
    static constexpr size_t kCublasLtWorkspaceSize = 16 * 1024 * 1024;
    // cuBLASLt may use the workspace asynchronously, so concurrent streams cannot share it.
    mutable std::shared_mutex cublaslt_mutex;
    std::unordered_map<c10::cuda::CUDAStream, torch::Tensor> cublaslt_workspaces;
    // Create one cuBLASLt handle per device so concurrent multi-GPU threads never share a handle across contexts.
    mutable std::unordered_map<int, cublasLtHandle_t> cublaslt_handles;
    bool use_pytorch_managed_cublaslt_handle;
    bool use_temp_cublaslt_workspace;

    // The locality domain of every SM, probed lazily
    std::mutex locality_mutex;
    torch::Tensor sm_locality_domains;
    // We need to balance the SMs across locality domains to provide simpler load balancing
    torch::Tensor balanced_sm_locality_domains;

    explicit Runtime() {
        // Whether to use PyTorch cuBLASLt
        // By default, we don't use it,
        // as `at::cuda::getCurrentCUDABlasLtHandle` has large CPU overhead with some PyTorch versions
        use_pytorch_managed_cublaslt_handle = deep_jit::get_env<int>("DG_USE_PYTORCH_CUBLASLT_HANDLE", 0) > 0;
        // Whether to create workspace tensor on each call instead of holding one.
        // Enabled by compute-sanitizer tests, which trigger `cudaErrorCudartUnloading`
        // when the workspace tensor is destructed after CUDA driver shutdown.
        use_temp_cublaslt_workspace = deep_jit::get_env<int>("DG_USE_TEMP_CUBLASLT_WORKSPACE", 0) > 0;
    }

    ~Runtime() noexcept(false) {
        if (not use_pytorch_managed_cublaslt_handle) {
            for (const auto& [device_index, handle] : cublaslt_handles) {
                if (handle != nullptr) {
                    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index));
                    DG_CUBLASLT_CHECK(cublasLtDestroy(handle));
                }
            }
        }
    }

    cublasLtHandle_t get_cublaslt_handle() const {
        if (use_pytorch_managed_cublaslt_handle)
            return at::cuda::getCurrentCUDABlasLtHandle();

        // Self-managed per-device handle
        int device_index = 0;
        DG_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_index));
        {
            const std::shared_lock lock(cublaslt_mutex);
            if (const auto iterator = cublaslt_handles.find(device_index); iterator != cublaslt_handles.end())
                return iterator->second;
        }
        const std::unique_lock lock(cublaslt_mutex);
        auto& handle = cublaslt_handles[device_index];
        if (handle == nullptr)
            DG_CUBLASLT_CHECK(cublasLtCreate(&handle));
        return handle;
    }

    torch::Tensor get_cublaslt_workspace(const c10::cuda::CUDAStream& stream) {
        const auto options = dtype(torch::kByte).device(stream.device());
        if (use_temp_cublaslt_workspace)
            return torch::empty({kCublasLtWorkspaceSize}, options);

        {
            const std::shared_lock lock(cublaslt_mutex);
            if (const auto iterator = cublaslt_workspaces.find(stream); iterator != cublaslt_workspaces.end())
                return iterator->second;
        }
        auto created = torch::empty({kCublasLtWorkspaceSize}, options);
        const std::unique_lock lock(cublaslt_mutex);
        return cublaslt_workspaces.try_emplace(stream, std::move(created)).first->second;
    }

    void set_num_sms(const int& new_num_sms) {
        DG_HOST_ASSERT(0 < new_num_sms and new_num_sms <= jit->device.get_num_sms());
        num_sms.store(new_num_sms, std::memory_order_relaxed);
    }

    int get_num_sms() {
        int current = num_sms.load(std::memory_order_relaxed);
        if (current == 0) {
            current = jit->device.get_num_sms();
            int expected = 0;
            if (not num_sms.compare_exchange_strong(expected, current, std::memory_order_relaxed))
                current = expected;
        }
        return current;
    }

    bool is_cublaslt_available() {
        return get_num_sms() == jit->device.get_num_sms();
    }

    void set_tc_util(const int& new_tc_util) {
        DG_HOST_ASSERT(0 <= new_tc_util and new_tc_util <= 100);
        tc_util.store(new_tc_util, std::memory_order_relaxed);
    }

    int get_tc_util() const {
        const int current = tc_util.load(std::memory_order_relaxed);
        return current == 0 ? 100 : current;
    }

};

inline auto runtime = deep_jit::LazyInit<Runtime>([](){ return std::make_shared<Runtime>(); });

}  // namespace deep_gemm
