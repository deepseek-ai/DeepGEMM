#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>

namespace deep_gemm {

using CUDAJIT = deep_jit::Runtime<deep_jit::CUDA>;

class KernelRuntime : public CUDAJIT {
    std::once_flag preload_once;
    bool preload_pending = env.get<bool>("JIT_PRELOAD", false) and not env.get<bool>("JIT_DRY_RUN", false);

public:
    using CUDAJIT::CUDAJIT;
    using CUDAJIT::compile;

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source,
                                    const CompilerOptions& options = {}) {
        if (preload_pending) {
            // Another Python thread can enter while the loader releases the GIL.
            pybind11::gil_scoped_release release;
            std::call_once(preload_once, [&] {
                pybind11::gil_scoped_acquire acquire;
                const auto entries = pybind11::module_::import("deep_gemm._preload").attr("compatible_entries")(
                    disk_cache.paths, config.include_prefixes, config.extra_signature, backend.compiler_info.version,
                    pybind11::make_tuple(device.get_arch(), device.get_arch(false)));
                for (const auto entry : entries) {
                    const auto dir = entry.cast<std::filesystem::path>();
                    mem_cache.get_or_create(dir.extension().string().substr(1), [&] {
                        return deep_jit::CUDA::load(dir, env);
                    });
                }
                preload_pending = false;
            });
        }
        return CUDAJIT::compile(name, source, options);
    }
};

inline deep_jit::LazyInit<KernelRuntime> jit(nullptr);

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto include_dir = library_root / "include";
    const auto config = deep_jit::Config(
        library_root,
        "DG",
        "cutlass-" + std::to_string(CUTLASS_VERSION),
        {include_dir},
        {"deep_gemm/"});

    jit = deep_jit::LazyInit<KernelRuntime>([config] {
        auto runtime = std::make_shared<KernelRuntime>(config);
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--diag-suppress=39,161,174,177,186,940");
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
        return runtime;
    });
}

}  // namespace deep_gemm
