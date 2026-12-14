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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
#define TB_MMA_FP8 1
#else
#define TB_MMA_FP8 0
#endif

// Each PTX operand is a distinct register input. Repeating a scalar in all
// four A slots can cause ptxas to rebuild the fragment before every MMA.
template<class T> struct Inputs {
    T a[4], positive[2], alternate[2];
    int iterations;
};

constexpr int unroll = 8;
template<int Registers, int Dot, int Lanes = 1, class T = Word, int Instructions = 1,
         int Chains = (Registers > 1 ? 4 : 8)>
struct Shape {
    using Scalar = T;
    static constexpr int regs = Registers, dot = Dot, instructions = Instructions;
    static constexpr int operations = 2 * Dot * Lanes * Registers;
    static constexpr bool tensor = Registers > 1;
    static constexpr int chains = Chains;
};

// One inline assembly block per kernel. Only a register countdown and a
// uniform back edge surround the eight rounds. Group equal signs so the
// two B fragments can be reused without building new inputs each round.
#define TB_FOUR(X) X X X X
#define TB_LOOP(COUNT, POS, NEG) \
    "{\n\t.reg .u32 remaining; .reg .pred again;\n\t" \
    "mov.u32 remaining, " COUNT ";\n\t" \
    "repeat_math:\n\t" TB_FOUR(POS) TB_FOUR(NEG) \
    "sub.u32 remaining, remaining, 1;\n\t" \
    "setp.ne.u32 again, remaining, 0;\n\t" \
    "@again bra.uni repeat_math;\n}"
#define TB_OUT8(R) R(c[0]), R(c[1]), R(c[2]), R(c[3]), R(c[4]), R(c[5]), R(c[6]), R(c[7])
#define TB_OUT16(R) TB_OUT8(R), R(c[8]), R(c[9]), R(c[10]), R(c[11]), R(c[12]), R(c[13]), R(c[14]), R(c[15])

// Eight scalar or packed vector chains. The input register at %9 stays
// fixed. %10 and %11 hold the positive and negative multipliers.
#define TB_NO_CVT(N)
#define TB_CVT8(N) "cvt.s32.s8 %" #N ", %" #N ";\n\t"
#define TB_CVT16(N) "cvt.s32.s16 %" #N ", %" #N ";\n\t"
#define TB_STEP(OP, B, CVT, N) OP " %" #N ", %9, " B ", %" #N ";\n\t" CVT(N)
#define TB_VECTOR_ROUND(OP, B, CVT) \
    TB_STEP(OP,B,CVT,0) TB_STEP(OP,B,CVT,1) TB_STEP(OP,B,CVT,2) TB_STEP(OP,B,CVT,3) \
    TB_STEP(OP,B,CVT,4) TB_STEP(OP,B,CVT,5) TB_STEP(OP,B,CVT,6) TB_STEP(OP,B,CVT,7)
#define TB_VECTOR_BODY(OP, CVT, OUT, IN, TYPE) \
    __device__ static void run(Scalar* c, const Inputs<Scalar>& in) { \
        asm volatile(TB_LOOP("%8", TB_VECTOR_ROUND(OP,"%10",CVT), TB_VECTOR_ROUND(OP,"%11",CVT)) \
            : TB_OUT8(OUT) : "r"(in.iterations), IN(TYPE(in.a[0])), IN(TYPE(in.positive[0])), \
              IN(TYPE(in.alternate[0])) : "memory"); \
    }
#define TB_VECTOR(NAME, OP, DOT, LANES, TYPE, OUT, IN, CAST) \
    struct NAME : Shape<1, DOT, LANES, TYPE> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = OP; \
        TB_VECTOR_BODY(OP, TB_NO_CVT, OUT, IN, CAST) \
    };
TB_VECTOR(I32,   "mad.lo.s32",    1, 1, Word,   "+r", "r", Word)
TB_VECTOR(I16,   "mad.wide.s16",  1, 1, Word,   "+r", "h", short)
TB_VECTOR(I8Dot, "dp4a.s32.s32",  4, 1, Word,   "+r", "r", Word)
TB_VECTOR(F32,   "fma.rn.f32",    1, 1, Word,   "+r", "r", Word)
TB_VECTOR(F16,   "fma.rn.f16x2",  1, 2, Word,   "+r", "r", Word)
TB_VECTOR(BF16,  "fma.rn.bf16x2", 1, 2, Word,   "+r", "r", Word)
TB_VECTOR(F64,   "fma.rn.f64",    1, 1, double, "+d", "d", double)

// Emulated MACs sign-extend the truncated value after every operation.
template<int Bits> struct Narrow;
#define TB_NARROW(BITS, CVT) \
    template<> struct Narrow<BITS> : Shape<1, 1, 1, Word, 2> { \
        static constexpr const char* name = "Narrow" #BITS; \
        static constexpr const char* instruction = "mad.lo.s32 + cvt.s32.s" #BITS; \
        TB_VECTOR_BODY("mad.lo.s32", CVT, "+r", "r", Word) \
    };
TB_NARROW(8, TB_CVT8)
TB_NARROW(16, TB_CVT16)
#undef TB_NARROW
#undef TB_VECTOR
#undef TB_VECTOR_BODY
#undef TB_VECTOR_ROUND
#undef TB_STEP
#undef TB_NO_CVT
#undef TB_CVT8
#undef TB_CVT16

// Four independent C/D fragments. Operand numbers after the accumulators
// are the iteration count, A, positive B, negative B and optional scale.
#define TB_MMA(OP, D, A, B, EXTRA) OP " " D ", " A ", " B ", " D EXTRA ";\n\t"
#define TB_ROUND4(OP, A, B, EXTRA) \
    TB_MMA(OP,"{%0,%1,%2,%3}",A,B,EXTRA) TB_MMA(OP,"{%4,%5,%6,%7}",A,B,EXTRA) \
    TB_MMA(OP,"{%8,%9,%10,%11}",A,B,EXTRA) TB_MMA(OP,"{%12,%13,%14,%15}",A,B,EXTRA)
#define TB_ROUND2(OP, A, B) \
    TB_MMA(OP,"{%0,%1}",A,B,"") TB_MMA(OP,"{%2,%3}",A,B,"") \
    TB_MMA(OP,"{%4,%5}",A,B,"") TB_MMA(OP,"{%6,%7}",A,B,"")
#define TB_ROUND2_8(OP, A, B) \
    TB_MMA(OP,"{%0,%1,%2,%3,%4,%5,%6,%7}",A,B,"") \
    TB_MMA(OP,"{%8,%9,%10,%11,%12,%13,%14,%15}",A,B,"")
#define TB_AB \
    "r"(in.a[0]), "r"(in.a[1]), "r"(in.a[2]), "r"(in.a[3]), \
    "r"(in.positive[0]), "r"(in.positive[1]), "r"(in.alternate[0]), "r"(in.alternate[1])
#define TB_VOLTA_AB \
    "r"(in.a[0]), "r"(in.a[1]), \
    "r"(in.positive[0]), "r"(in.positive[1]), "r"(in.alternate[0]), "r"(in.alternate[1])
#define TB_MMA4(NAME, K, LANES, OP, A, POS, NEG, EXTRA, ...) \
    struct NAME : Shape<4, K, LANES> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = OP; \
        __device__ static void run(Scalar* c, const Inputs<Scalar>& in) { \
            asm volatile(TB_LOOP("%16", TB_ROUND4(OP,A,POS,EXTRA), TB_ROUND4(OP,A,NEG,EXTRA)) \
                : TB_OUT16("+r") : "r"(in.iterations), __VA_ARGS__ : "memory"); \
        } \
    };
#define TB_MMA2(NAME, K, LANES, TYPE, OUT, OP, A, POS, NEG, ...) \
    struct NAME : Shape<2, K, LANES, TYPE> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = OP; \
        __device__ static void run(Scalar* c, const Inputs<Scalar>& in) { \
            asm volatile(TB_LOOP("%8", TB_ROUND2(OP,A,POS), TB_ROUND2(OP,A,NEG)) \
                : TB_OUT8(OUT) : "r"(in.iterations), __VA_ARGS__ : "memory"); \
        } \
    };
#define TB_MMA2_8(NAME, K, OP) \
    struct NAME : Shape<8, K, 1, Word, 1, 2> { \
        static constexpr const char* name = #NAME; \
        static constexpr const char* instruction = OP; \
        __device__ static void run(Scalar* c, const Inputs<Scalar>& in) { \
            asm volatile(TB_LOOP("%16", TB_ROUND2_8(OP, "{%17,%18}", "{%19,%20}"), \
                                        TB_ROUND2_8(OP, "{%17,%18}", "{%21,%22}")) \
                : TB_OUT16("+r") : "r"(in.iterations), TB_VOLTA_AB : "memory"); \
        } \
    };
#define TB_M16(K, TYPES) "mma.sync.aligned.m16n8k" #K ".row.col." TYPES
#define MMA32(NAME, K, TYPES) \
    TB_MMA4(NAME, K, 1, TB_M16(K,TYPES), "{%17,%18,%19,%20}", "{%21,%22}", "{%23,%24}", "", TB_AB)
#define MMA16(NAME, K, TYPES) \
    TB_MMA2(NAME, K, 2, Word, "+r", TB_M16(K,TYPES), "{%9,%10,%11,%12}", "{%13,%14}", "{%15,%16}", TB_AB)
#define SCALED(NAME, K, TYPES, SCALE) \
    TB_MMA4(NAME, K, 1, TB_M16(K,"kind::" TYPES), "{%17,%18,%19,%20}", "{%21,%22}", "{%23,%24}", \
            ", %25, {0,0}, %25, {0,0}", TB_AB, "r"(SCALE))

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
SCALED(MX4, 64, "mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", 0x7f7f7f7fu)
SCALED(NV4, 64, "mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3", 0x38383838u)
SCALED(MX6E3, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e3m2.e3m2.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX6E2, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e2m3.e2m3.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX8E4, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0", 0x7f7f7f7fu)
SCALED(MX8E5, 32, "mxf8f6f4.block_scale.scale_vec::1X.f32.e5m2.e5m2.f32.ue8m0", 0x7f7f7f7fu)

TB_MMA2(MF64, 4, 1, double, "+d", "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64",
        "{%9}", "{%10}", "{%11}", "d"(in.a[0]), "d"(in.positive[0]), "d"(in.alternate[0]))
TB_MMA2(TuringI4, 32, 1, Word, "+r", "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32",
        "{%9}", "{%10}", "{%11}", "r"(in.a[0]), "r"(in.positive[0]), "r"(in.alternate[0]))
TB_MMA2(TuringI8, 16, 1, Word, "+r", "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32",
        "{%9}", "{%10}", "{%11}", "r"(in.a[0]), "r"(in.positive[0]), "r"(in.alternate[0]))
TB_MMA2(TuringF16Low, 8, 2, Word, "+r", TB_M16(8,"f16.f16.f16.f16"),
        "{%9,%10}", "{%11}", "{%12}", "r"(in.a[0]), "r"(in.a[1]), "r"(in.positive[0]), "r"(in.alternate[0]))
TB_MMA4(TuringF16, 8, 1, TB_M16(8,"f32.f16.f16.f32"), "{%17,%18}", "{%19}", "{%20}", "",
        "r"(in.a[0]), "r"(in.a[1]), "r"(in.positive[0]), "r"(in.alternate[0]))
TB_MMA2_8(VoltaF16, 4, "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32")
TB_MMA4(VoltaF16Low, 4, 2, "mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16",
        "{%17,%18}", "{%19,%20}", "{%21,%22}", "", TB_VOLTA_AB)
TB_MMA2_8(VoltaI8, 16, "wmma.mma.sync.aligned.row.col.m16n16k16.s32.s8.s8.s32")

#undef SCALED
#undef MMA16
#undef MMA32
#undef TB_M16
#undef TB_MMA2_8
#undef TB_MMA2
#undef TB_MMA4
#undef TB_VOLTA_AB
#undef TB_AB
#undef TB_ROUND2_8
#undef TB_ROUND2
#undef TB_ROUND4
#undef TB_MMA
#undef TB_OUT16
#undef TB_OUT8
#undef TB_LOOP
#undef TB_FOUR
} // namespace tb::cuda::ops
