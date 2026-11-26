#pragma once

#include "core/device.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::common {

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
// Their static shared storage also counts against the default limit, so explicitly
// admit the requested dynamic capacity even when it alone fits within 48 KiB.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false>
int prepare_shared() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        static std::atomic<std::uint64_t> configured_mask{0};
        if (device >= 0 && device < 64) {
            const std::uint64_t bit = std::uint64_t{1} << device;
            if ((configured_mask.load(std::memory_order_acquire) & bit) == 0) {
                CUDA_CHECK(
                    cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
                configured_mask.fetch_or(bit, std::memory_order_release);
            }
        } else {
            CUDA_CHECK(
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
        }
        return Bytes;
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

} // namespace ninfer::ops::common
