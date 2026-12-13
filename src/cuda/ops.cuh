// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>

namespace tb::cuda::ops {
using Word = unsigned int;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1200 || __CUDA_ARCH_SPECIFIC__ == 1210))
#define TB_MMA_12X 1
#else
#define TB_MMA_12X 0
#endif

// One step per thread. A full warp MMA contributes 2*M*N*K operations.
// "dot" is the number of products contributing to each output element.
template<int Registers, int Dot, int Lanes = 1, class T = Word>
struct Shape {
    using Scalar = T;
    static constexpr int regs = Registers, dot = Dot, lanes = Lanes;
    static constexpr int instructions = 1;
    static constexpr int operations = 2 * Dot * Lanes * Registers;
    static constexpr bool tensor = Registers > 1;
};

#define VECTOR(NAME, BASE, OP) \
    struct NAME : BASE { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = OP; \
        __device__ static void step(Word* c, Word a, Word b) { \
            asm volatile(OP " %0, %1, %2, %0;" : "+r"(c[0]) : "r"(a), "r"(b)); \
        } \
    };
using ScalarMad = Shape<1, 1>;
using PackedFma = Shape<1, 1, 2>;
using Dot4 = Shape<1, 4>;
VECTOR(I32, ScalarMad, "mad.lo.s32")
VECTOR(I8Dot, Dot4, "dp4a.s32.s32")
VECTOR(F32, ScalarMad, "fma.rn.f32")
VECTOR(F16, PackedFma, "fma.rn.f16x2")
VECTOR(BF16, PackedFma, "fma.rn.bf16x2")
#undef VECTOR

// Emulated narrow signed accumulators: truncate and sign extend after EACH MAC.
template<int Bits> struct Narrow : ScalarMad {
    static constexpr int instructions = 2;
    static constexpr const char* name = Bits == 8 ? "Narrow8" : "Narrow16";
    static constexpr const char* instruction = Bits == 8 ?
        "mad.lo.s32 + cvt.s32.s8" : "mad.lo.s32 + cvt.s32.s16";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mad.lo.s32 %0, %1, %2, %0;" : "+r"(c[0]) : "r"(a), "r"(b));
        if constexpr (Bits == 8) asm volatile("cvt.s32.s8 %0, %0;" : "+r"(c[0]));
        else asm volatile("cvt.s32.s16 %0, %0;" : "+r"(c[0]));
    }
};
struct I16 : ScalarMad {
    static constexpr const char* name = "I16";
    static constexpr const char* instruction = "mad.wide.s16";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c[0]) : "h"(short(a)), "h"(short(b)));
    }
};
struct F64 : Shape<1, 1, 1, double> {
    static constexpr const char* name = "F64";
    static constexpr const char* instruction = "fma.rn.f64";
    __device__ static void step(double* c, double a, double b) {
        asm volatile("fma.rn.f64 %0, %1, %2, %0;" : "+d"(c[0]) : "d"(a), "d"(b));
    }
};

// For these shapes A is four registers and B is two. Reuse a uniform
// fragment so the inner loop is register-only. C/D are either four 32-bit
// accumulators or two registers with two FP16 accumulators each.
#define MMA32(NAME, K, TYPES) \
    struct NAME : Shape<4, K> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = "mma.sync.aligned.m16n8k" #K ".row.col." TYPES; \
        __device__ static void step(Word* c, Word a, Word b) { \
            asm volatile("mma.sync.aligned.m16n8k" #K ".row.col." TYPES \
                " {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};" \
                : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a), "r"(b)); \
        } \
    };
#define MMA16(NAME, K, TYPES) \
    struct NAME : Shape<2, K, 2> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = "mma.sync.aligned.m16n8k" #K ".row.col." TYPES; \
        __device__ static void step(Word* c, Word a, Word b) { \
            asm volatile("mma.sync.aligned.m16n8k" #K ".row.col." TYPES \
                " {%0,%1}, {%2,%2,%2,%2}, {%3,%3}, {%0,%1};" \
                : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b)); \
        } \
    };

MMA32(MI4, 64, "s32.s4.s4.s32")
MMA32(MI8, 32, "s32.s8.s8.s32")
MMA32(MF16, 16, "f32.f16.f16.f32")
MMA16(MF16Low, 16, "f16.f16.f16.f16")
MMA32(MBF16, 16, "f32.bf16.bf16.f32")
MMA32(MTF32, 8, "f32.tf32.tf32.f32")
MMA32(ME4, 32, "f32.e4m3.e4m3.f32")
MMA16(ME4Low, 32, "f16.e4m3.e4m3.f16")
MMA32(ME5, 32, "f32.e5m2.e5m2.f32")
MMA16(ME5Low, 32, "f16.e5m2.e5m2.f16")
MMA32(ME2, 32, "kind::f8f6f4.f32.e2m1.e2m1.f32")
MMA16(ME2Low, 32, "kind::f8f6f4.f16.e2m1.e2m1.f16")
MMA32(ME3, 32, "kind::f8f6f4.f32.e3m2.e3m2.f32")
MMA16(ME3Low, 32, "kind::f8f6f4.f16.e3m2.e3m2.f16")
MMA32(ME23, 32, "kind::f8f6f4.f32.e2m3.e2m3.f32")
MMA16(ME23Low, 32, "kind::f8f6f4.f16.e2m3.e2m3.f16")

#define SCALED(NAME, K, TYPES, SCALE) \
    struct NAME : Shape<4, K> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = "mma.sync.aligned.m16n8k" #K ".row.col.kind::" TYPES; \
        __device__ static void step(Word* c, Word a, Word b) { \
            asm volatile("mma.sync.aligned.m16n8k" #K ".row.col.kind::" TYPES \
                " {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3}," \
                " %6, {0,0}, %6, {0,0};" \
                : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a), "r"(b), "r"(SCALE)); \
        } \
    };
SCALED(MX4, 64, "mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", 0x7f7f7f7fu)
SCALED(NV4, 64, "mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3", 0x38383838u)
SCALED(MX6E3, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e3m2.e3m2.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX6E2, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e2m3.e2m3.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX8E4, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX8E5, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e5m2.e5m2.f32.ue8m0", 0x7f7f7f7fu)
#undef SCALED
#undef MMA16
#undef MMA32

struct MF64 : Shape<2, 4, 1, double> {
    static constexpr const char* name = "MF64";
    static constexpr const char* instruction = "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64";
    __device__ static void step(double* c, double a, double b) {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"
                     " {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+d"(c[0]), "+d"(c[1]) : "d"(a), "d"(b));
    }
};

struct TuringI4 : Shape<2, 32> {
    static constexpr const char* name = "TuringI4";
    static constexpr const char* instruction = "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32"
                     " {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
    }
};
struct TuringI8 : Shape<2, 16> {
    static constexpr const char* name = "TuringI8";
    static constexpr const char* instruction = "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32"
                     " {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
    }
};
struct TuringF16Low : Shape<2, 8, 2> {
    static constexpr const char* name = "TuringF16Low";
    static constexpr const char* instruction = "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16"
                     " {%0,%1}, {%2,%2}, {%3}, {%0,%1};"
                     : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
    }
};
struct TuringF16 : Shape<4, 8> {
    static constexpr const char* name = "TuringF16";
    static constexpr const char* instruction = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32";
    __device__ static void step(Word* c, Word a, Word b) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
                     " {%0,%1,%2,%3}, {%4,%4}, {%5}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a), "r"(b));
    }
};
} // namespace tb::cuda::ops
