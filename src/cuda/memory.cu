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
    if (m.id.rfind("alloc_", 0) == 0) m.engine = "Allocator";
    else if (m.id == "host") m.engine = "CPU";
    else if (m.id == "d2d" || m.id == "p2p_copy" || m.id.rfind("h2d_", 0) == 0 ||
             m.id.rfind("d2h_", 0) == 0) m.engine = "CUDA copy";
    else m.engine = "SM";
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

// Run four 16-byte transactions per trip. Only the tail may be partial.
// The caller checks the first address, so the first transaction is unconditional.
#define TB_ADVANCE "add.u64 ptr, ptr, stride; setp.lt.u64 valid, ptr, end;\n\t"
#define TB_WALK(OP) \
    OP TB_ADVANCE "@valid " OP TB_ADVANCE "@valid " OP TB_ADVANCE "@valid " OP TB_ADVANCE \
    "@valid bra walk;\n\t"
#define TB_RANGE \
    ".reg .pred valid; .reg .u64 ptr, stride, end; .reg .b32 v<4>;\n\t" \
    "mov.u64 ptr, %0; mov.u64 end, %1; mov.u64 stride, %2;\n\t"

__global__ void write_stream(uint4* data, size_t count, unsigned seed) {
    const unsigned tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= count) return;
    const size_t stride = size_t(blockDim.x) * gridDim.x * sizeof(uint4);
    // Compute a different store pattern per thread before entering the loop.
    const unsigned x = tid * 2654435761u + seed;
    asm volatile("{" TB_RANGE "walk:\n\t"
        TB_WALK("st.global.v4.u32 [ptr], {%3,%4,%5,%6};\n\t") "}"
        :: "l"(data + tid), "l"(data + count), "l"(stride),
           "r"(x), "r"(~x), "r"(x ^ seed), "r"(x + seed) : "memory");
}

__global__ void read_stream(const uint4* data, size_t count) {
    const unsigned tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= count) return;
    const size_t stride = size_t(blockDim.x) * gridDim.x * sizeof(uint4);
    // Volatile PTX loads survive even without a reduction or a sink store.
    asm volatile("{" TB_RANGE "walk:\n\t"
        TB_WALK("ld.volatile.global.v4.u32 {v0,v1,v2,v3}, [ptr];\n\t") "}"
        :: "l"(data + tid), "l"(data + count), "l"(stride) : "memory");
}
#undef TB_RANGE
#undef TB_WALK
#undef TB_ADVANCE

// Cache operators require ordinary loads. Keep each load live with two
// ternary XORs. Write one checksum word per thread across all passes.
#define TB_CACHE(OP) \
    "{ .reg .pred more; .reg .u64 ptr; .reg .u32 passes; .reg .b32 v<4>, sum;\n\t" \
    "mov.u32 passes, %4; mov.b32 sum, 0;\n\t" \
    "next_pass: mov.u64 ptr, %1;\n\t" \
    "read_line: " OP " {v0,v1,v2,v3}, [ptr];\n\t" \
    "lop3.b32 sum, sum, v0, v1, 0x96; lop3.b32 sum, sum, v2, v3, 0x96;\n\t" \
    "add.u64 ptr, ptr, %3; setp.lt.u64 more, ptr, %2; @more bra read_line;\n\t" \
    "sub.u32 passes, passes, 1; setp.ne.u32 more, passes, 0; @more bra next_pass;\n\t" \
    "mov.b32 %0, sum; }" \
    : "=r"(checksum) : "l"(data + first), "l"(data + count), "l"(stride), "r"(passes) : "memory"
template<bool l1>
__global__ void read_cache(const uint4* data, size_t count, int passes, unsigned* sink) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned first = l1 ? threadIdx.x : tid;
    if (first >= count) return;
    const size_t stride = size_t(l1 ? blockDim.x : blockDim.x * gridDim.x) * sizeof(uint4);
    unsigned checksum;
    if constexpr (l1) asm volatile(TB_CACHE("ld.global.ca.v4.u32"));
    else asm volatile(TB_CACHE("ld.global.cg.v4.u32"));
    sink[tid] = checksum;
}
#undef TB_CACHE

// Sattolo's shuffle creates exactly one cycle. Following the next index is
// a true data dependency. Store one link per 128 B to reduce spatial hits.
std::vector<unsigned> make_links(size_t bytes) {
    std::vector<unsigned> next(bytes / line_bytes);
    std::iota(next.begin(), next.end(), 0u);
    std::mt19937 rng(42);
    for (size_t i = next.size() - 1; i > 0; --i) std::swap(next[i], next[rng() % i]);
    return next;
}
// Store absolute addresses once so each dependent load supplies the
// next address directly. Index scaling is outside the latency interval.
using Address = unsigned long long;
constexpr size_t addresses_per_line = line_bytes / sizeof(Address);
__global__ void scatter_links(Address* data, const unsigned* next, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i * addresses_per_line] = reinterpret_cast<Address>(data + next[i] * addresses_per_line);
}
#define TB_LOAD4(OP) OP OP OP OP
#define TB_CHASE(OP) \
    "{ .reg .pred again; .reg .u32 n; mov.u32 n, %1;\n\t" \
    "follow: " TB_LOAD4(TB_LOAD4(OP)) TB_LOAD4(TB_LOAD4(OP)) \
    "sub.u32 n, n, 1; setp.ne.u32 again, n, 0; @again bra.uni follow; }" \
    : "+l"(address) : "n"(steps / 32) : "memory"
template<bool l1>
__global__ void chase(Address* cursor) {
    static_assert(steps % 32 == 0);
    Address address = *cursor;
    if constexpr (l1) asm volatile(TB_CHASE("ld.global.ca.u64 %0, [%0];\n\t"));
    else asm volatile(TB_CHASE("ld.global.cg.u64 %0, [%0];\n\t"));
    *cursor = address;
}
#undef TB_CHASE
#undef TB_LOAD4

enum class Level { l1, l2, stream, remote };
const char* load_method = "CUDA events, volatile 128-bit reads, 16384 dependent 64-bit loads/sample, 128 B stride";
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
    Buffer sink((l1 || level == Level::l2) ? blocks * block_size * sizeof(unsigned) : 0);
    Timer timer;
    unsigned seed = 123;
    auto write = [&] { write_stream<<<blocks, block_size>>>(data, count, seed++); };
    auto read = [&] {
        if (l1) read_cache<true><<<blocks, block_size>>>(data, count, passes, sink.as<unsigned>());
        else if (level == Level::l2) read_cache<false><<<blocks, block_size>>>(data, count, passes, sink.as<unsigned>());
        else read_stream<<<blocks, block_size>>>(data, count);
    };
    write();
    CUDA_CHECK(cudaGetLastError());
    if (level == Level::stream || level == Level::remote)
        m.write = sample(r.options, [&] { return m.bytes / (timer.ms(write) * 1e6); });
    m.read = sample(r.options, [&] { return bytes_per_pass * passes / (timer.ms(read) * 1e6); });

    if (monitor) m.bandwidth_clock_mhz = monitor->snapshot().memory_mhz;
    if (level == Level::stream) {
        // Check the last (possibly partial) grid stride before installing links.
        uint4 tail;
        CUDA_CHECK(cudaMemcpy(&tail, data + count - 1, sizeof tail, cudaMemcpyDeviceToHost));
        const unsigned tid = (count - 1) % (blocks * block_size);
        const unsigned x = tid * 2654435761u + (seed - 1);
        if (tail.x != x || tail.y != ~x || tail.z != (x ^ (seed - 1)) || tail.w != x + (seed - 1))
            throw std::runtime_error("stream store verification failed");
    }
    auto links = make_links(m.bytes);
    Buffer next(links.size() * sizeof(unsigned));
    CUDA_CHECK(cudaMemcpy(next.p, links.data(), links.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    scatter_links<<<(links.size() + 255) / 256, 256>>>(static_cast<Address*>(ptr),
                                                     next.as<unsigned>(), links.size());
    CUDA_CHECK(cudaGetLastError());
    Buffer position(sizeof(Address));
    auto cursor = position.as<Address>();
    Address base = reinterpret_cast<Address>(ptr);
    CUDA_CHECK(cudaMemcpy(cursor, &base, sizeof base, cudaMemcpyHostToDevice));
    m.latency_ns = sample(r.options, [&] {
        if (level == Level::l2) {
            // Re-prime every sample. The start event follows this read on
            // the same stream and the cursor lives in a different buffer.
            read_cache<false><<<blocks, block_size>>>(data, count, 1, sink.as<unsigned>());
            CUDA_CHECK(cudaGetLastError());
        }
        double ms = timer.ms([&] {
            if (l1) chase<true><<<1, 1>>>(cursor);
            else chase<false><<<1, 1>>>(cursor);
        });
        return ms * 1e6 / steps;
    });
    Address got;
    unsigned want = 0;
    CUDA_CHECK(cudaMemcpy(&got, cursor, sizeof got, cudaMemcpyDeviceToHost));
    for (int i = 0; i < (r.options.warmup + r.options.samples) * steps; ++i) want = links[want];
    if (got != base + size_t(want) * line_bytes) throw std::runtime_error("pointer chase verification failed");
}

// Prepare copy sources through the host before timing. The copy-only suite
// launches no user kernels, including for initialization and validation.
void seed_device(void* dst, size_t bytes) {
    std::vector<unsigned> chunk(std::min(bytes, MiB) / sizeof(unsigned));
    std::mt19937 rng(42);
    for (auto& x : chunk) x = rng();
    for (size_t i = 0; i < bytes; i += MiB) {
        size_t length = std::min(MiB, bytes - i);
        reinterpret_cast<unsigned char*>(chunk.data())[length - 1] = 0x1c;
        CUDA_CHECK(cudaMemcpy(static_cast<char*>(dst) + i, chunk.data(), length, cudaMemcpyHostToDevice));
    }
}

void copy_test(const Options& o, Memory& m, void* dst, const void* src, cudaMemcpyKind kind,
               bool pageable = false, int peer = -1) {
    m.latency_kind = "synchronized_4B_copy";
    m.method = pageable ? "Host clock incl. pageable staging" : "CUDA events";
    m.method += peer >= 0 ? ", cudaMemcpyPeerAsync" : ", cudaMemcpyAsync";
    m.method += ", payload once, 4 B host-synchronized latency";
    auto enqueue = [&](size_t bytes) {
        if (peer >= 0) CUDA_CHECK(cudaMemcpyPeerAsync(dst, peer, src, o.device, bytes));
        else CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind));
    };
    auto sync_ns = [&](size_t bytes) {
        return host_ns([&] {
            enqueue(bytes);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        });
    };
    Timer timer;
    m.copy = sample(o, [&] {
        if (pageable) return m.bytes / sync_ns(m.bytes);
        return m.bytes / (timer.ms([&] { enqueue(m.bytes); }) * 1e6);
    });
    m.latency_ns = sample(o, [&] { return sync_ns(4); });
    unsigned char tail;
    auto p = static_cast<const unsigned char*>(dst) + m.bytes - 1;
    if (kind == cudaMemcpyDeviceToHost) tail = *p;
    else CUDA_CHECK(cudaMemcpy(&tail, p, 1, cudaMemcpyDeviceToHost));
    const unsigned char want = kind == cudaMemcpyHostToDevice ? 0x35 :
                               kind == cudaMemcpyDeviceToHost ? 0x2d : 0x1c;
    if (tail != want) throw std::runtime_error("copy verification failed");
}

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

void peer_access(const Report& r, Memory& m, bool copy) {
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
    if (copy) {
        Buffer local(m.bytes);
        seed_device(local.p, m.bytes);
        copy_test(r.options, m, peer.data, local.p, cudaMemcpyDeviceToDevice, false, dst);
    } else {
        gpu_access(r, m, peer.data, Level::remote);
    }
}

} // namespace

void memory(Report& r, const Monitor& monitor) {
    const auto& o = r.options;
    const auto& d = r.device;
    size_t bytes = o.size_mib ? o.size_mib * MiB : std::max<size_t>(128 * MiB, 3 * d.l2_bytes);
    bytes = (bytes + 255) / 256 * 256;
    test(r, monitor, "d2d", "GPU -> GPU local", "cudaMalloc", bytes, "cudaMemcpyAsync", [&](Memory& m) {
        Buffer src(bytes), dst(bytes);
        seed_device(src.p, bytes);
        copy_test(o, m, dst.p, src.p, cudaMemcpyDeviceToDevice);
        m.bandwidth_clock_mhz = monitor.snapshot().memory_mhz;
    });
    for (bool pin : {false, true}) {
        for (bool h2d : {true, false}) {
            test(r, monitor, pin ? (h2d ? "h2d_pinned" : "d2h_pinned") : (h2d ? "h2d_pageable" : "d2h_pageable"),
                 h2d ? "Host -> GPU" : "GPU -> Host", pin ? "cudaHostAlloc" : "malloc", bytes,
                 "cudaMemcpyAsync", [&](Memory& m) {
                Host host(bytes, pin);
                Buffer gpu(bytes);
                std::memset(host.p, h2d ? 0x35 : 0x2d, bytes);
                if (h2d) {
                    copy_test(o, m, gpu.p, host.p, cudaMemcpyHostToDevice, !pin);
                } else {
                    CUDA_CHECK(cudaMemcpy(gpu.p, host.p, bytes, cudaMemcpyHostToDevice));
                    std::memset(host.p, 0, bytes);
                    copy_test(o, m, host.p, gpu.p, cudaMemcpyDeviceToHost, !pin);
                }
            });
        }
    }
    if (o.peer >= 0)
        test(r, monitor, "p2p_copy", "GPU -> GPU peer", "cudaMalloc", bytes, "cudaMemcpyPeerAsync",
             [&](Memory& m) { peer_access(r, m, true); });
    if (o.suite == "copy") return;

    test(r, monitor, "l1", "GPU L1 target", "cudaMalloc", l1_bytes,
         "CUDA events, ld.global.ca.v4.u32, 64 passes/block, 16384 dependent loads/sample, 128 B stride",
         [&](Memory& m) {
        Buffer buf(m.bytes);
        gpu_access(r, m, buf.p, Level::l1);
    });
    test(r, monitor, "l2", "GPU L2 target", "cudaMalloc", d.l2_bytes / 2 / 256 * 256,
         "CUDA events, ld.global.cg.v4.u32, re-primed L2, dependent 64-bit loads", [&](Memory& m) {
        if (m.bytes < 256) return unsupported(m, "L2 size unavailable");
        Buffer buf(m.bytes);
        gpu_access(r, m, buf.p, Level::l2);
    });
    test(r, monitor, "device", bytes > 2*d.l2_bytes && d.l2_bytes ? "VRAM (HBM/GDDR)" : "Global (mixed)",
         "cudaMalloc", bytes, load_method, [&](Memory& m) {
        Buffer buf(bytes);
        gpu_access(r, m, buf.p, Level::stream, &monitor);
    });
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
             "cudaMalloc", bytes, load_method, [&](Memory& m) { peer_access(r, m, false); });
    test(r, monitor, "host", "Host RAM / CPU", "malloc", bytes,
         "Host clock, one CPU thread, uint64 sum / memset / memcpy, 16384 dependent loads/sample, 128 B stride",
         [&](Memory& m) { host_access(o, m); });
    allocation(r, monitor);
}
} // namespace tb::cuda
