// SPDX-License-Identifier: Apache-2.0
#include "common.cuh"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>

namespace tb::cuda {
namespace {
constexpr size_t MiB = 1u << 20;
using Clock = std::chrono::steady_clock;
template<class F> double host_ns(F f) {
    auto t = Clock::now();
    f();
    return std::chrono::duration<double, std::nano>(Clock::now() - t).count();
}

struct Host {
    void* p = nullptr;
    bool pinned;
    Host(size_t size, bool pin) : pinned(pin) {
        if (pinned) CUDA_CHECK(cudaHostAlloc(&p, size, cudaHostAllocMapped));
        else if (!(p = std::malloc(size))) throw std::bad_alloc();
    }
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    ~Host() { if (pinned) cudaFreeHost(p); else std::free(p); }
};

template<class F>
void test(Report& r, const Monitor& monitor, const char* id, std::string path, const char* allocation,
          size_t bytes, std::string method, F run) {
    Memory m;
    m.id = id;
    m.path = std::move(path);
    m.allocation = allocation;
    m.bytes = bytes;
    m.method = std::move(method);
    try {
        run(m);
        if (m.status == "ok" && !m.latency_ns.samples.empty()) m.clocks = monitor.snapshot();
    }
    catch (const std::exception& e) {
        m.status = "error";
        m.reason = e.what();
        m.read = m.write = m.copy = m.latency_ns = m.allocation_us = Stats{};
    }
    r.memory.push_back(std::move(m));
}
void unsupported(Memory& m, const std::string& reason) {
    m.status = "unsupported";
    m.reason = reason;
}

void allocation(Report& r, const Monitor& monitor) {
    for (int kind = 0; kind < 3; ++kind) {
        test(r, monitor, kind == 0 ? "alloc_host" : kind == 1 ? "alloc_pinned" : "alloc_device",
             "Allocate", kind == 0 ? "malloc" : kind == 1 ? "cudaHostAlloc" : "cudaMalloc",
             MiB, "Host clock, allocation call only, 1 MiB, no first touch or free", [&](Memory& m) {
            m.allocation_us = sample(r.options, [&] {
                void* p = nullptr;
                double ns = host_ns([&] {
                    if (kind == 0) p = std::malloc(MiB);
                    else if (kind == 1) CUDA_CHECK(cudaHostAlloc(&p, MiB, cudaHostAllocMapped));
                    else CUDA_CHECK(cudaMalloc(&p, MiB));
                });
                if (!p) throw std::bad_alloc();
                if (kind == 0) std::free(p);
                else if (kind == 1) CUDA_CHECK(cudaFreeHost(p));
                else CUDA_CHECK(cudaFree(p));
                return ns / 1e3;
            });
        });
    }
}

constexpr int block_size = 256;
constexpr unsigned line_bytes = 128;
constexpr unsigned words_per_line = line_bytes / sizeof(unsigned);
constexpr int steps = 16384;
constexpr size_t l1_bytes = 16 * 1024;

__global__ void write_stream(uint4* data, size_t count, unsigned seed) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        unsigned x = unsigned(i) * 2654435761u + seed;
        data[i] = make_uint4(x, ~x, x ^ seed, x + seed);
    }
}

template<bool l1>
__device__ __forceinline__ uint4 load128(const uint4* p) {
    uint4 v;
    if constexpr (l1)
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    else
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

template<bool l1>
__global__ void read_stream(const uint4* data, size_t count, int passes, unsigned* sink) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = l1 ? threadIdx.x : tid;
    const int stride = l1 ? blockDim.x : blockDim.x * gridDim.x;
    uint4 sum{};
    #pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
        #pragma unroll 4
        for (size_t j = first; j < count; j += stride) {
            auto v = load128<l1>(data + j);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }
    sink[tid] = sum.x ^ sum.y ^ sum.z ^ sum.w;
}

// Sattolo's shuffle creates exactly one cycle. Following the next index is
// a true data dependency. Store one link per 128 B to reduce spatial hits.
std::vector<unsigned> make_links(size_t bytes) {
    std::vector<unsigned> next(bytes / line_bytes);
    std::iota(next.begin(), next.end(), 0u);
    std::mt19937 rng(42);
    for (size_t i = next.size() - 1; i > 0; --i) std::swap(next[i], next[rng() % i]);
    return next;
}
__global__ void scatter_links(unsigned* data, const unsigned* next, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i * words_per_line] = next[i];
}
template<bool l1>
__global__ void chase(const unsigned* data, unsigned* cursor) {
    unsigned index = *cursor;
    #pragma unroll 32
    for (int i = 0; i < steps; ++i) {
        const unsigned* p = data + size_t(index) * words_per_line;
        if constexpr (l1) asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(index) : "l"(p) : "memory");
        else asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(index) : "l"(p) : "memory");
    }
    *cursor = index;
}

enum class Level { l1, l2, stream, remote };
const char* load_method = "CUDA events, ld.global.cg.v4.u32, 16384 dependent random loads/sample, 128 B stride";
void gpu_access(const Report& r, Memory& m, void* ptr, Level level, const Monitor* monitor = nullptr) {
    const int blocks = r.device.multiprocessors * 8;
    const bool l1 = level == Level::l1;
    const size_t count = m.bytes / sizeof(uint4);
    const size_t bytes_per_pass = l1 ? m.bytes * blocks : m.bytes;
    const int passes = l1 ? 64 : level == Level::l2 ?
        int(std::clamp(512 * MiB / m.bytes, size_t(1), size_t(128))) : 1;
    m.read_passes = passes;
    m.latency_kind = "gpu_dependent_load";
    auto data = static_cast<uint4*>(ptr);
    Buffer sink(blocks * block_size * sizeof(unsigned));
    Timer timer;
    unsigned seed = 123;
    auto write = [&] { write_stream<<<blocks, block_size>>>(data, count, seed++); };
    auto read = [&] {
        if (l1) read_stream<true><<<blocks, block_size>>>(data, count, passes, sink.as<unsigned>());
        else read_stream<false><<<blocks, block_size>>>(data, count, passes, sink.as<unsigned>());
    };
    write();
    CUDA_CHECK(cudaGetLastError());
    if (level == Level::stream || level == Level::remote)
        m.write = sample(r.options, [&] { return m.bytes / (timer.ms(write) * 1e6); });
    m.read = sample(r.options, [&] { return bytes_per_pass * passes / (timer.ms(read) * 1e6); });

    if (monitor) m.bandwidth_clock_mhz = monitor->snapshot().memory_mhz;
    auto links = make_links(m.bytes);
    Buffer next(links.size() * sizeof(unsigned));
    CUDA_CHECK(cudaMemcpy(next.p, links.data(), links.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    scatter_links<<<(links.size() + 255) / 256, 256>>>(static_cast<unsigned*>(ptr),
                                                     next.as<unsigned>(), links.size());
    CUDA_CHECK(cudaGetLastError());
    Buffer position(sizeof(unsigned));
    auto cursor = position.as<unsigned>();
    CUDA_CHECK(cudaMemset(cursor, 0, sizeof(unsigned)));
    m.latency_ns = sample(r.options, [&] {
        if (level == Level::l2) {
            // Re-prime every sample. The start event follows this read on
            // the same stream and the cursor lives in a different buffer.
            read_stream<false><<<blocks, block_size>>>(data, count, 1, sink.as<unsigned>());
            CUDA_CHECK(cudaGetLastError());
        }
        double ms = timer.ms([&] {
            if (l1) chase<true><<<1, 1>>>(static_cast<unsigned*>(ptr), cursor);
            else chase<false><<<1, 1>>>(static_cast<unsigned*>(ptr), cursor);
        });
        return ms * 1e6 / steps;
    });
    unsigned got, want = 0;
    CUDA_CHECK(cudaMemcpy(&got, cursor, sizeof got, cudaMemcpyDeviceToHost));
    for (int i = 0; i < (r.options.warmup + r.options.samples) * steps; ++i) want = links[want];
    if (got != want) throw std::runtime_error("pointer chase verification failed");
}

void copy_test(const Options& o, Memory& m, void* dst, const void* src, cudaMemcpyKind kind) {
    m.latency_kind = "synchronized_4B_copy";
    auto copy = [&](size_t bytes) {
        return host_ns([&] {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        });
    };
    m.copy = sample(o, [&] { return m.bytes / copy(m.bytes); });
    m.latency_ns = sample(o, [&] { return copy(4); });
    // Validate the tail outside the timed region. The small latency copy
    // only touches the first four bytes.
    unsigned char tail;
    auto p = static_cast<const unsigned char*>(dst) + m.bytes - 1;
    if (kind == cudaMemcpyDeviceToHost) tail = *p;
    else CUDA_CHECK(cudaMemcpy(&tail, p, 1, cudaMemcpyDeviceToHost));
    unsigned char want = kind == cudaMemcpyHostToDevice ? 0x35 :
                         kind == cudaMemcpyDeviceToHost ? 0x2d : 0x1c;
    if (tail != want) throw std::runtime_error("copy verification failed");
}
const char* copy_method = "Host clock, cudaMemcpyAsync + stream sync, payload counted once, 4 B latency";

void host_access(const Options& o, Memory& m) {
    m.latency_kind = "cpu_dependent_load";
    m.read_passes = 1;
    Host src(m.bytes, false), dest(m.bytes, false);
    std::memset(src.p, 0x35, m.bytes);
    std::memset(dest.p, 0xab, m.bytes);
    auto words = static_cast<uint64_t*>(src.p);
    m.read = sample(o, [&] {
        return m.bytes / host_ns([&] {
            auto sum = std::accumulate(words, words + m.bytes / sizeof(*words), uint64_t{0});
            asm volatile("" :: "r"(sum) : "memory");
        });
    });
    m.write = sample(o, [&] {
        return m.bytes / host_ns([&] {
            std::memset(dest.p, 0x5a, m.bytes);
            asm volatile("" ::: "memory");
        });
    });
    m.copy = sample(o, [&] {
        return m.bytes / host_ns([&] {
            std::memcpy(dest.p, src.p, m.bytes);
            asm volatile("" ::: "memory");
        });
    });
    auto links = make_links(m.bytes);
    auto data = static_cast<unsigned*>(dest.p);
    for (size_t i = 0; i < links.size(); ++i) data[i * words_per_line] = links[i];
    unsigned index = 0;
    m.latency_ns = sample(o, [&] {
        return host_ns([&] {
            for (int i = 0; i < steps; ++i) index = data[size_t(index) * words_per_line];
            asm volatile("" :: "r"(index) : "memory");
        }) / steps;
    });
}

void peer_access(const Report& r, Memory& m) {
    int src = r.device.index, dst = r.options.peer, access;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access, src, dst));
    if (!access) return unsupported(m, "no direct peer access");
    auto enabled = cudaDeviceEnablePeerAccess(dst, 0);
    if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    else CUDA_CHECK(enabled);
    struct Cleanup {
        int src, dst;
        bool disable;
        void* data = nullptr;
        ~Cleanup() {
            if (data) {
                cudaSetDevice(dst);
                cudaFree(data);
            }
            cudaSetDevice(src);
            if (disable) cudaDeviceDisablePeerAccess(dst);
        }
    } peer{src, dst, enabled == cudaSuccess};
    CUDA_CHECK(cudaSetDevice(dst));
    CUDA_CHECK(cudaMalloc(&peer.data, m.bytes));
    CUDA_CHECK(cudaSetDevice(src));
    gpu_access(r, m, peer.data, Level::remote);
}

} // namespace

void memory(Report& r, const Monitor& monitor) {
    const auto& o = r.options;
    const auto& d = r.device;
    size_t bytes = o.size_mib ? o.size_mib * MiB : std::max<size_t>(128 * MiB, 3 * d.l2_bytes);
    bytes = (bytes + 255) / 256 * 256;
    test(r, monitor, "l1", "GPU L1 target", "cudaMalloc", l1_bytes,
         "CUDA events, ld.global.ca.v4.u32, 64 passes/block, 16384 dependent loads/sample, 128 B stride",
         [&](Memory& m) {
        Buffer buf(m.bytes);
        gpu_access(r, m, buf.p, Level::l1);
    });
    test(r, monitor, "l2", "GPU L2 target", "cudaMalloc", d.l2_bytes / 2 / 256 * 256, load_method, [&](Memory& m) {
        if (m.bytes < 256) return unsupported(m, "L2 size unavailable");
        Buffer buf(m.bytes);
        gpu_access(r, m, buf.p, Level::l2);
    });
    test(r, monitor, "device", bytes > 2*d.l2_bytes && d.l2_bytes ? "VRAM (HBM/GDDR)" : "Global (mixed)",
         "cudaMalloc", bytes, load_method, [&](Memory& m) {
        Buffer buf(bytes);
        gpu_access(r, m, buf.p, Level::stream, &monitor);
    });
    test(r, monitor, "d2d", "GPU -> GPU local", "cudaMalloc", bytes, copy_method, [&](Memory& m) {
        Buffer src(bytes), dst(bytes);
        CUDA_CHECK(cudaMemset(src.p, 0x1c, bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        copy_test(o, m, dst.p, src.p, cudaMemcpyDeviceToDevice);
        m.bandwidth_clock_mhz = monitor.snapshot().memory_mhz;
    });
    test(r, monitor, "host", "Host RAM / CPU", "malloc", bytes,
         "Host clock, one CPU thread, uint64 sum / memset / memcpy, 16384 dependent loads/sample, 128 B stride",
         [&](Memory& m) { host_access(o, m); });
    for (bool pin : {false, true}) {
        for (bool h2d : {true, false}) {
            test(r, monitor, pin ? (h2d ? "h2d_pinned" : "d2h_pinned") : (h2d ? "h2d_pageable" : "d2h_pageable"),
                 h2d ? "Host -> GPU" : "GPU -> Host", pin ? "cudaHostAlloc" : "malloc", bytes,
                 copy_method, [&](Memory& m) {
                Host host(bytes, pin);
                Buffer gpu(bytes);
                std::memset(host.p, 0x35, bytes);
                CUDA_CHECK(cudaMemset(gpu.p, 0x2d, bytes));
                CUDA_CHECK(cudaDeviceSynchronize());
                if (h2d) copy_test(o, m, gpu.p, host.p, cudaMemcpyHostToDevice);
                else copy_test(o, m, host.p, gpu.p, cudaMemcpyDeviceToHost);
            });
        }
    }
    test(r, monitor, "mapped", "GPU / mapped host", "cudaHostAlloc", bytes, load_method, [&](Memory& m) {
        Host host(bytes, true);
        std::memset(host.p, 0x35, bytes);
        void* gpu;
        CUDA_CHECK(cudaHostGetDevicePointer(&gpu, host.p, 0));
        gpu_access(r, m, gpu, Level::remote);
    });
    test(r, monitor, "ats", d.c2c.value_or(false) ? "GPU / ATS + C2C" : "GPU / ATS", "malloc",
         bytes, load_method, [&](Memory& m) {
        if (!d.ats) return unsupported(m, "host page tables unavailable");
        Host host(bytes, false);
        std::memset(host.p, 0x35, bytes);
        gpu_access(r, m, host.p, Level::remote);
    });
    if (o.peer >= 0)
        test(r, monitor, "p2p", "P2P GPU " + std::to_string(d.index) + " -> " + std::to_string(o.peer),
             "cudaMalloc", bytes, load_method, [&](Memory& m) { peer_access(r, m); });
    allocation(r, monitor);
}
} // namespace tb::cuda
