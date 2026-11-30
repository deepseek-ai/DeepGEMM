#pragma once

#include <cstdint>

namespace deep_gemm {

struct KGroupedBf16ZeroArgs {
    const int32_t* ends;
    const void* c;
    void* d;
    uint64_t count;
    int32_t groups;
};

}  // namespace deep_gemm
