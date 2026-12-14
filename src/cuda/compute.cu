// SPDX-License-Identifier: Apache-2.0
#include "common.cuh"
#include "ops.cuh"
#include "rates.hpp"
#include <cstring>
#include <type_traits>
#include <string_view>

namespace tb::cuda {
#ifdef TB_SASS
const char* sass(std::string_view sm, std::string_view op);
#endif
namespace {
using namespace ops;

enum Target { base, fp16vec, dp4a, volta, volta72, turing, ampere, int4, fp64mma, fp8mma, blackwell12 };
constexpr int threads = 128;

// Check the actual selected image as well as the GPU. The forward-compatible
// PTX image, for example, cannot use architecture-specific Blackwell ops.
__global__ void image_info(int* info) {
#ifdef __CUDA_ARCH__
    info[0] = __CUDA_ARCH__ / 10;
    info[1] = TB_MMA_12X;
#endif
}
__host__ __device__ constexpr bool compiled(Target target, int sm, bool sm12a) {
    switch (target) {
        case base: return sm >= 50;
        case fp16vec: return sm >= 53;
        case dp4a: return sm == 61 || sm >= 70;
        case volta: return sm == 70 || sm == 72;
        case volta72: return sm == 72;
        case turing: return sm == 75;
        case ampere: return sm >= 80;
        case int4: return sm >= 80 && sm < 90;
        case fp64mma: return sm == 80 || sm == 90 || sm == 100 || sm == 103;
        case fp8mma: return TB_MMA_FP8 && (sm == 89 || sm == 120 || sm == 121);
        case blackwell12: return sm12a;
    }
    return false;
}
const char* requirement(Target t) {
    switch (t) {
        case base: return "requires SM 5.0+";
        case fp16vec: return "requires SM 5.3+";
        case dp4a: return "requires SM 6.1 or 7.0+";
        case volta: return "requires SM 7.0 or 7.2 image";
        case volta72: return "requires SM 7.2 image";
        case turing: return "requires SM 7.5 image";
        case ampere: return "requires SM 80+";
        case int4: return "INT4 MMA path enabled for SM 80-89";
        case fp64mma: return "FP64 MMA path enabled for SM 80/90/100/103";
        case fp8mma: return TB_MMA_FP8
            ? "native FP8 warp MMA path enabled for SM 89/120/121"
            : "requires CUDA 12.4+ for FP8 MMA PTX";
        case blackwell12: return "requires sm_120a or sm_121a image";
    }
    return "";
}

// Take both timestamps on the same thread. Subtract within a block, since
// clock64 offsets need not agree across SMs. Only one lane writes a record.
struct TickSpan { unsigned long long cycles, ns; };
struct Interval { unsigned long long cycles, start_ns, end_ns; };
__device__ __forceinline__ TickSpan timestamp() {
    TickSpan t;
    asm volatile("mov.u64 %0, %%clock64; mov.u64 %1, %%globaltimer;"
                 : "=l"(t.cycles), "=l"(t.ns) :: "memory");
    return t;
}
template<class Op, Target target>
__global__ void throughput(typename Op::Scalar* out,
                           const volatile Inputs<typename Op::Scalar>* params, Interval* spans) {
#ifdef __CUDA_ARCH__
    if constexpr (compiled(target, __CUDA_ARCH__ / 10, TB_MMA_12X)) {
        using T = typename Op::Scalar;
        T c[Op::chains * Op::regs]{};
        // Volatile reads prevent constant folding and rematerialization.
        // All lanes preload the same operands before the start barrier.
        Inputs<T> in;
        in.iterations = params->iterations;
        #pragma unroll
        for (int q = 0; q < (Op::tensor ? 4 : 1); ++q) in.a[q] = params->a[q];
        #pragma unroll
        for (int q = 0; q < (Op::tensor ? 2 : 1); ++q) {
            in.positive[q] = params->positive[q];
            in.alternate[q] = params->alternate[q];
        }
        __syncthreads();
        auto begin = timestamp();
        Op::run(c, in);
        __syncthreads();
        auto end = timestamp();
        if (threadIdx.x == 0)
            spans[blockIdx.x] = {end.cycles - begin.cycles, begin.ns, end.ns};
        // Only the correctness launch needs the actual results. The timed
        // launch writes one timestamp record per block after the loop.
        if (!out) return;
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        #pragma unroll
        for (int k = 0; k < Op::chains; ++k) {
            #pragma unroll
            for (int j = 0; j < Op::regs; ++j)
                out[tid + (k * Op::regs + j) * stride] = c[k * Op::regs + j];
        }
    }
#endif
}

// All reference results are small powers of two, exactly representable in
// both packed lanes. Test one warp with +1 * +1 before allowing a score.
template<class T> T expected(const std::string& acc, unsigned n) {
    if constexpr (std::is_same_v<T, double>) return n;
    if (acc == "FP16" || acc == "BF16") {
        Word biased = (acc == "FP16" ? 15 : 127) + unsigned(std::log2(n));
        return (biased << (acc == "FP16" ? 10 : 7)) * 0x10001u;
    }
    if (acc == "FP32") {
        float f = float(n);
        Word w;
        std::memcpy(&w, &f, sizeof f);
        return w;
    }
    return n;
}

struct Runner {
    Report& report;
    const Monitor& monitor;
    int arch[2]{};
    bool counting = true;
    int supported = 0;
    double target_ms = 0;
    Buffer output;
    Buffer spans;
    std::vector<Interval> host_spans;
    Timer timer;
    Runner(Report& r, const Monitor& telemetry)
        : report(r), monitor(telemetry), output(32 * 128),
          spans(r.device.multiprocessors * 8 * sizeof(Interval)),
          host_spans(r.device.multiprocessors * 8) {
        image_info<<<1, 1>>>(output.as<int>());
        cudaError_t err = cudaGetLastError();
        if (err == cudaErrorNoKernelImageForDevice && r.device.sm < 75)
            throw std::runtime_error("no kernel image for SM < 7.5 (CUDA 13+ dropped Maxwell/Pascal/Volta offline codegen; build with CUDA 12.x)");
        CUDA_CHECK(err);
        CUDA_CHECK(cudaMemcpy(arch, output.p, sizeof arch, cudaMemcpyDeviceToHost));
    }

    double record_interval(Compute& row) {
        CUDA_CHECK(cudaMemcpy(host_spans.data(), spans.p, row.blocks * sizeof(Interval),
                              cudaMemcpyDeviceToHost));
        // globaltimer is common across SMs. Use the envelope, not the sum or
        // mean of overlapping block runtimes, for device-wide throughput.
        auto first = host_spans.front().start_ns, last = host_spans.front().end_ns;
        double cycles = 0, ns = 0;
        for (int i = 0; i < row.blocks; ++i) {
            const auto& t = host_spans[i];
            if (t.end_ns <= t.start_ns) throw std::runtime_error("invalid compute timer interval");
            first = std::min(first, t.start_ns);
            last = std::max(last, t.end_ns);
            cycles += t.cycles;
            ns += t.end_ns - t.start_ns;
        }
        row.sm_clock_mhz.add(cycles * 1000 / ns);
        const double ms = (last - first) / 1e6;
        row.elapsed_ms.add(ms);
        return ms;
    }

    template<class Op, Target target = base>
    void test(const char* input, const char* acc, typename Op::Scalar one,
              typename Op::Scalar minus, const char* implementation = "native") {
        using T = typename Op::Scalar;
        const int sm = report.device.sm;
        const bool has_tensor = !Op::tensor || report.device.tensor_profile != "none";
        const bool available = has_tensor &&
                               compiled(target, arch[0], arch[1]) &&
                               compiled(target, sm, sm == 120 || sm == 121);
        if (counting) {
            if (available) ++supported;
            return;
        }
        Compute row;
        row.unit = Op::tensor ? "tensor" : "vector";
        row.input = input;
        row.accumulator = acc;
        row.instruction = Op::instruction;
        row.kernel = Op::name;
        row.image = std::to_string(arch[0]) + (arch[1] ? "a" : "");
        row.implementation = implementation;
        if (!available) {
            row.status = "unsupported";
            row.reason = has_tensor ? requirement(target) : "no Tensor Cores on this GPU";
        } else try {
#ifdef TB_SASS
            if (arch[0] == report.device.sm)
                row.build_sass = sass(row.image, row.kernel);
#endif
            Inputs<T> in;
            for (auto& a : in.a) a = one;
            for (auto& a : in.positive) a = one;
            for (auto& a : in.alternate) a = one;
            Buffer params(sizeof in);
            auto upload = [&](int iterations) {
                in.iterations = iterations;
                CUDA_CHECK(cudaMemcpy(params.p, &in, sizeof in, cudaMemcpyHostToDevice));
            };
            auto verify = [&](T want) {
                upload(1);
                throughput<Op, target><<<1, 32>>>(output.as<T>(), params.as<Inputs<T>>(), spans.as<Interval>());
                CUDA_CHECK(cudaGetLastError());
                T got[32 * Op::chains * Op::regs];
                CUDA_CHECK(cudaMemcpy(got, output.p, sizeof got, cudaMemcpyDeviceToHost));
                for (T value : got)
                    if (value != want) throw std::runtime_error("MAC check failed: got " +
                        std::to_string(value) + ", expected " + std::to_string(want));
            };
            verify(expected<T>(acc, unroll * Op::dot));
            // Exercise wraparound instead of giving the two emulated input
            // widths identical data. Check sign extension on a real overflow.
            if constexpr (std::is_same_v<Op, Narrow<8>> || std::is_same_v<Op, Narrow<16>>) {
                const Word x = row.input == "INT8" ? 127u : 32767u;
                in.a[0] = x;
                in.positive[0] = in.alternate[0] = x;
                Word mask = row.accumulator == "INT8" ? 255u : 65535u;
                Word wrapped = (unroll * x * x) & mask;
                if (wrapped > mask / 2) wrapped |= ~mask;
                verify(wrapped);
                minus = 0u - x;
            }
            // Equal positive and negative contributions keep accumulators bounded.
            for (auto& a : in.alternate) a = minus;
            verify(T(0));
            int resident;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, throughput<Op, target>, threads, 0));
            if (resident < 1) throw std::runtime_error("no resident compute blocks");
            row.blocks = report.device.multiprocessors * std::min(8, resident);
            row.threads = threads;
            row.chains = Op::chains;
            row.unroll = unroll;
            row.ops_per_thread_step = Op::operations;
            row.instructions_per_step = Op::instructions;
            auto run = [&] {
                return timer.ms([&] {
                    throughput<Op, target><<<row.blocks, threads>>>(
                        nullptr, params.as<Inputs<T>>(), spans.as<Interval>());
                });
            };
            upload(8);
            run();
            upload(64);
            double pilot = run();
            // Aim for millisecond-scale samples even on low-rate FP64 paths.
            row.iterations = int(std::clamp(64.0 * 4.0 / std::max(0.001, pilot), 8.0, 65536.0));
            row.operations = uint64_t(row.blocks) * threads * row.iterations *
                             unroll * row.chains * Op::operations;
            upload(row.iterations);
            for (int i = 0; i < report.options.warmup; ++i) run();
            double measured_ms = 0;
            while (measured_ms < target_ms || row.elapsed_ms.samples.size() < size_t(report.options.samples)) {
                row.kernel_ms.add(run());
                measured_ms += record_interval(row);
            }
            row.clocks = monitor.snapshot();
            compute_rates(report.device, row);
        } catch (const std::exception& e) {
            row.status = "error";
            row.reason = e.what();
        }
        report.compute.push_back(std::move(row));
    }
};
void visit_tests(Runner& r) {
    r.test<Narrow<8>>("INT8", "INT8", 1, ~0u, "emulated");
    r.test<Narrow<16>>("INT8", "INT16", 1, ~0u, "emulated");
    r.test<I8Dot, dp4a>("INT8", "INT32", 0x01010101, ~0u);
    r.test<Narrow<16>>("INT16", "INT16", 1, ~0u, "emulated");
    r.test<I16>("INT16", "INT32", 1, ~0u, "widening");
    r.test<I32>("INT32", "INT32", 1, ~0u);
    r.test<F16, fp16vec>("FP16", "FP16", 0x3c003c00, 0xbc00bc00);
    r.test<BF16, ampere>("BF16", "BF16", 0x3f803f80, 0xbf80bf80);
    r.test<F32>("FP32", "FP32", 0x3f800000, 0xbf800000);
    r.test<F64>("FP64", "FP64", 1., -1.);

    if (r.report.device.sm == 70 || r.report.device.sm == 72) {
        r.test<MI4, int4>("INT4", "INT32", 0x11111111, ~0u);
        r.test<VoltaI8, volta72>("INT8", "INT32", 0x01010101, ~0u);
        r.test<VoltaF16, volta>("FP16", "FP32", 0x3c003c00, 0xbc00bc00);
        r.test<VoltaF16Low, volta>("FP16", "FP16", 0x3c003c00, 0xbc00bc00);
    } else if (r.report.device.sm == 75) {
        r.test<TuringI4, turing>("INT4", "INT32", 0x11111111, ~0u);
        r.test<TuringI8, turing>("INT8", "INT32", 0x01010101, ~0u);
        r.test<TuringF16Low, turing>("FP16", "FP16", 0x3c003c00, 0xbc00bc00);
        r.test<TuringF16, turing>("FP16", "FP32", 0x3c003c00, 0xbc00bc00);
    } else {
        r.test<MI4, int4>("INT4", "INT32", 0x11111111, ~0u);
        r.test<MI8, ampere>("INT8", "INT32", 0x01010101, ~0u);
        r.test<MF16, ampere>("FP16", "FP32", 0x3c003c00, 0xbc00bc00);
        r.test<MF16Low, ampere>("FP16", "FP16", 0x3c003c00, 0xbc00bc00);
    }
    r.test<MBF16, ampere>("BF16", "FP32", 0x3f803f80, 0xbf80bf80);
    r.test<MTF32, ampere>("TF32", "FP32", 0x3f800000, 0xbf800000);
    r.test<MF64, fp64mma>("FP64", "FP64", 1., -1.);
    r.test<ME4, fp8mma>("FP8.E4M3", "FP32", 0x38383838, 0xb8b8b8b8);
    r.test<ME4Low, fp8mma>("FP8.E4M3", "FP16", 0x38383838, 0xb8b8b8b8);
    r.test<ME5, fp8mma>("FP8.E5M2", "FP32", 0x3c3c3c3c, 0xbcbcbcbc);
    r.test<ME5Low, fp8mma>("FP8.E5M2", "FP16", 0x3c3c3c3c, 0xbcbcbcbc);
    r.test<ME3, blackwell12>("FP6.E3M2", "FP32", 0x0c0c0c0c, 0x2c2c2c2c);
    r.test<ME3Low, blackwell12>("FP6.E3M2", "FP16", 0x0c0c0c0c, 0x2c2c2c2c);
    r.test<ME23, blackwell12>("FP6.E2M3", "FP32", 0x08080808, 0x28282828);
    r.test<ME23Low, blackwell12>("FP6.E2M3", "FP16", 0x08080808, 0x28282828);
    r.test<ME2, blackwell12>("FP4.E2M1", "FP32", 0x08080808, 0x28282828);
    r.test<ME2Low, blackwell12>("FP4.E2M1", "FP16", 0x08080808, 0x28282828);
    r.test<MX8E4, blackwell12>("MXFP8.E4M3", "FP32", 0x38383838, 0xb8b8b8b8);
    r.test<MX8E5, blackwell12>("MXFP8.E5M2", "FP32", 0x3c3c3c3c, 0xbcbcbcbc);
    r.test<MX6E3, blackwell12>("MXFP6.E3M2", "FP32", 0x0c0c0c0c, 0x2c2c2c2c);
    r.test<MX6E2, blackwell12>("MXFP6.E2M3", "FP32", 0x08080808, 0x28282828);
    r.test<MX4, blackwell12>("MXFP4", "FP32", 0x22222222, 0xaaaaaaaa);
    r.test<NV4, blackwell12>("NVFP4", "FP32", 0x22222222, 0xaaaaaaaa);
}
} // namespace

void compute(Report& report, const Monitor& monitor) {
    Runner r(report, monitor);
    // Use the identical device/image checks for planning and execution.
    visit_tests(r);
    if (r.supported) r.target_ms = 1000.0 * report.options.duration_s / r.supported;
    r.counting = false;
    visit_tests(r);
}
} // namespace tb::cuda
