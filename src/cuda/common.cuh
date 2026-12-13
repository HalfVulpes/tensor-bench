// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backend.hpp"
#include <cuda_runtime.h>

namespace tb::cuda {
inline void check(cudaError_t code, const char* expr) {
    if (code != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(code));
    }
}
#define CUDA_CHECK(expr) ::tb::cuda::check((expr), #expr)

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { CUDA_CHECK(cudaMalloc(&p, bytes)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};
struct Event {
    cudaEvent_t ev;
    Event() { CUDA_CHECK(cudaEventCreate(&ev)); }
    ~Event() { cudaEventDestroy(ev); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
struct Timer {
    Event start, stop;
    template <class Launch> double ms(Launch launch) {
        CUDA_CHECK(cudaEventRecord(start.ev));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop.ev));
        CUDA_CHECK(cudaEventSynchronize(stop.ev));
        float t;
        CUDA_CHECK(cudaEventElapsedTime(&t, start.ev, stop.ev));
        return t;
    }
};
} // namespace tb::cuda
