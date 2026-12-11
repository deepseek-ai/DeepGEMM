#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <deep_jit/backend/cuda/backend.hpp>

#include "apis/config.hpp"
#include "apis/attention.hpp"
#include "apis/einsum.hpp"
#include "apis/epilogue_class.hpp"
#include "apis/experimental.hpp"
#include "apis/hyperconnection.hpp"
#include "apis/gemm.hpp"
#include "apis/layout.hpp"
#include "apis/locality_domain.hpp"
#include "apis/mega_moe_inference.hpp"
#include "apis/mega_mhc_inference.hpp"
#include "apis/mega_gate.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

// ReSharper disable once CppParameterMayBeConstPtrOrRef
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepGEMM C++ library";

    // Register JIT objects
    using JIT = deep_gemm::CUDAJIT;
    pybind11::class_<JIT, std::shared_ptr<JIT>>(m, "Runtime", pybind11::module_local());
    m.def("get_jit", []() -> std::shared_ptr<JIT> { return deep_gemm::jit.get(); });

    // Register config APIs
    deep_gemm::config::register_apis(m);

    // Register locality domain APIs
    deep_gemm::locality_domain::register_apis(m);

    // Register epilogue classes
    deep_gemm::epilogue_class::register_apis(m);

    // Register kernels
    // TODO: make SM80 incompatible issues raise errors
    deep_gemm::attention::register_apis(m);
    deep_gemm::einsum::register_apis(m);
    deep_gemm::hyperconnection::register_apis(m);
    deep_gemm::gemm::register_apis(m);
    deep_gemm::layout::register_apis(m);
    deep_gemm::mega_moe::inference::register_apis(m);
    deep_gemm::mega_mhc::register_apis(m);
    deep_gemm::mega_gate::register_apis(m);

    // Register experimental kernels
    deep_gemm::experimental::register_apis(m);
}
