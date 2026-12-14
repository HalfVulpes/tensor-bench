# Measurement methods

## Reproducing a run

Use the same GPU, build targets, driver, working set, and timing options.
Record other GPU workloads and any power or clock settings. Device indices
follow `CUDA_VISIBLE_DEVICES`. All compute rates use the SM count visible
to the process, which can differ from the board's physical count.

```bash
./build/tensor-bench --suite compute --duration 60 --numa strict --json > report.json
./build/tensor-bench --suite copy --size-mib 512
./build/tensor-bench --suite memory --device 0 --peer 1 --numa strict
```

The last command requires two GPUs. Swap the device and peer to test
the reverse direction. The selected GPU executes the kernel.

- The default compute budget is 60 seconds of in-kernel loop time, split
  equally across supported paths. Each path gets at least seven samples.
  The last sample runs to completion.
- `--samples N` alone selects a fixed count. With an explicit `--duration`,
  that count is a minimum. `--duration 0` disables time-based sampling.
  `--quick` defaults to one warm-up and three samples. Explicit values win.
- Memory tests always use a fixed count and report medians. Warm-ups,
  validation, and memory tests are outside the compute budget.
- `--numa auto` tries the CUDA host node, the PCI sysfs node, then a sole
  online node. CPU affinity respects the caller's allowed CPUs. The main
  thread requests `MPOL_BIND` for subsequent allocations. `strict` treats
  binding failures as errors. `off` keeps the caller's policy.

## Compute

[The kernels](../src/cuda/compute.cu) use inline PTX with register operands.
Vector operations run per thread. Tensor operations use warp-level
[`mma.sync`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).
Each kernel checks arithmetic on a single warp before timing. The inner
loop uses eight independent vector chains or four matrix chains, unrolled
eight times. [One PTX block per path](../src/cuda/ops.cuh) specifies the
operands, accumulator order, countdown, and branch. Positive and negative
inputs each run for four rounds. A pilot run targets roughly 4 ms per sample.

Each dense multiply-add counts as two operations. A warp MMA counts
`2 * M * N * K` operations. A vector `dp4a` counts eight per thread.
Asterisks mark emulated narrow integer accumulators. Block scales are one.
The benchmark excludes sparsity, WGMMA, and tcgen05. Some device peaks
require those newer matrix instructions. Application throughput also
depends on memory traffic, data layout, and scheduling.

| Field | Calculation |
| --- | --- |
| Avg MHz | Mean of in-kernel clock estimates over timed samples |
| vs Reference | Signed difference from [CUDA's reported peak clock](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html), in MHz and percent |
| Actual | Mean of `operations / elapsed_ms / 1e9`, in TFLOP/s or TOPS |
| Theory | `visible SMs * Avg MHz * operations per SM per cycle / 1e6` |
| Eff. | `100 * Actual / Theory`. Values over 100% retain their value and carry a warning |
| Ginst/s | Billions of explicit inner-loop warp PTX instructions per second |
| I/SM/cyc | Mean inner-loop warp instructions per SM per measured cycle |

Each block loads its operands once, synchronizes, reads
[clock64 and globaltimer](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-globaltimer),
runs the arithmetic loop, synchronizes, then records its end time.
Only validation launches store every accumulator. Timed launches write one
timestamp record per block. The grid is capped at the estimated resident
block count. Block scheduling and synchronization can still affect timing.

`elapsed_ms` spans the earliest block start through the last block finish
on the common global timer. The SM frequency estimate uses
`1000 * sum(cycle deltas) / sum(ns deltas)`. For comparison, the
`kernel_elapsed_ms` CUDA events cover the entire launch, including operand
setup and timestamp stores. Both exclude the host copy of the timestamps.
Unknown coefficients leave Theory and Eff. blank.

When comparing with 0.2.0, use `kernel_elapsed_ms` for the previous
whole-launch timing convention. Starting in 0.2.1, compute scores use
`elapsed_ms` for the arithmetic interval. For a like-for-like comparison,
average `operations_per_sample / kernel_elapsed_ms / 1e9` over the samples.

### Checking generated code

The default build runs [the SASS audit](../tools/sass.py) when Python 3,
`cuobjdump`, and `cu++filt` are available. It rejects memory instructions
and constant operands between timer reads, missing loop branches, or counts
other than 64 vector operations or 32 warp MMAs per loop. It also checks
the explicit truncations in emulated MACs. If extra instructions exceed
half the number of MAC instructions, the build and `--details` flag the
loop for review. This can include assembler scheduling padding. The machine-code
test also checks the widths and counts of the load/store kernels. Run
`./make.sh test` after changing the CUDA toolkit or architecture targets.

PTX still passes through NVIDIA's assembler. Register assignment and
scheduling can vary by toolchain. The check covers compiled device images.
The program reports incomplete coverage if it cannot match an image or
if the build omitted the audit (`-DTB_SASS=OFF`). A driver JIT compilation
can produce different machine code.

For example, 170 SMs at 2800 MHz and 512 operations per SM per cycle
give 243.712 TFLOP/s. At 241.47 TFLOP/s, efficiency is 99.1%. A 2400 MHz
reference gives a clock change of +400 MHz (+16.7%).

### Issue rates and the independent throughput check

For a given SM version, input, and accumulator, `SM_RATE` is the current
rate divided by the highest corresponding rate in the [embedded table](../src/cuda/sm_rates.csv).
For example, the SM 120 BF16-to-FP32 entries are 512 and 1024 operations
per SM per cycle, so the lower rate is 1/2. The calculation applies this
factor once.

#### Resource Manager selectors

For GPUs with SM version 75 or later, including A100, H100, and B200, the Linux backend
matches the PCI address and uses temporary handles to query
[NVIDIA's Resource Manager (RM)](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gr.h).
These GET requests report the driver's current state. They cannot establish
permanent hardware fuse settings.

- V2 (`0x2080123c`) requests all selectors and reads each by index.
  V1 (`0x20801230`) fills any missing fields among its nine selectors.
  This recovers DP on a Blackwell V2 reply that omits it and also works
  when the entire V2 query fails.
- The optional throttle query (`0x2080123d`) returns a mask, a credit value, or both.
  A zero mask is a valid reading. An unsupported query (RM status `0x56`
  on some Ampere and Ada drivers) leaves the controls unavailable and
  preserves the selectors. The controls are diagnostic only.

| Kernel path | Primary selector | If missing |
| --- | --- | --- |
| Tensor FP16 to FP16 | FMLA16 | Table |
| Tensor FP16 or BF16 to FP32 | FMLA32 | Table |
| Tensor TF32 to FP32 | IMLA4 | FMLA32 |
| Unscaled FP8 E4M3 or E5M2 to FP32 | IMLA2 | FMLA32 |
| Unscaled FP8 E4M3 or E5M2 to FP16 | IMLA0 | FMLA16 |
| Tensor INT8 or INT4 to INT32 | IMLA0 | Table |
| SM 120/121 FP6 or padded FP4.E2M1 to FP16 or FP32, MXFP6 to FP32 | IMLA1 | Table |
| Tensor FP64 to FP64 | DP | Table |
| Vector FP32 FMA | FFMA | SM arithmetic rate |

Code 0 means full issue. On SM 75 through 119, codes 1 through 5 select
`1 / (1 << code)`. On SM 120 and 121, code **3 means 1/2**. This mapping
comes from GB202 measurements. For example, an RTX 5090 delivered 491.7
TFLOP/s for FP8 with FP32 accumulation versus 980.8 with FP16 accumulation.
Both paths have the same full peak. The reported codes were IMLA2 = 3
and IMLA0 = 0. The model applies the same decoding to SM 121.

Only a missing primary selector permits the alternate FMLA selector.
An unrecognized code, including any other nonzero SM 120/121 code,
uses the same-SM table (`~`). A rate shared by every product for an SM
needs no product name match. For rates that vary, the CUDA name selects
the profile and can misidentify unusual SKUs. If the profile is unknown
and no selector resolves the rate, Theory and Eff. stay blank.

On SM 120/121, the `t_fp6_fp32` column covers all IMLA1 paths above.
Their full peak is 2048 operations per SM per cycle. IMLA1 = 3 on the
RTX 5090 gives 1024, while IMLA1 = 0 on the RTX PRO 6000 gives 2048.
Block-scaled MXFP8 uses `t_mxfp8_fp32` (2048), and packed MXFP4 and
NVFP4 share `t_nvfp4_fp32` (4096). These paths use the full table rate
independently of IMLA1 and IMLA2.

#### Independent throughput check

An inferred fraction (`^`) fills missing labels only. It never changes
Theory or Eff. A `!` beside Observed flags a conflict. A `?` means
inconclusive.

The comparison uses at least two successful, non-emulated rows in the
same unit. It uses median operations per SM per cycle, falling back to
median throughput for the group if any row lacks clock samples. Divide each
speed by its scale, then divide by the largest scaled speed in that group.
The fastest scaled row has Observed = 1 by construction.

| Tensor inputs | Relative scale |
| --- | ---: |
| TF32 with FP32 accumulation | 0.5 |
| FP16, BF16 | 1 |
| FP8, FP6, padded FP4, MXFP8, MXFP6, INT8 | 2 |
| Packed MXFP4, NVFP4, INT4 | 4 |

The padded FP4 path uses K=32 and the packed FP4 paths use K=64.
Tensor FP64 uses the table's FP64-to-FP16 ratio. Vector scales use the
architectural FP32 rate as the reference. For example, on an RTX 5090
the vector FP64 peak is 4 operations per SM per cycle versus 256 for
FP32. This 1/64 ratio is the expected scale. Reaching 4 counts as full
issue, and the tensor DP selector does not change the vector peak.
The nearest power-of-two fraction
from 1 to 1/32 is accepted within 20% relative error. These are heuristic
comparisons. They cannot detect uniform slowdowns or isolate hardware
limits from instruction costs and competing workloads.

### Rate table sources

The table holds dense operations per SM per cycle for vector (`v_`) and
tensor (`t_`) paths. A zero coefficient means unavailable. Historical rows
provide context. The kernels require SM 5.0 or newer (vector-only on GPUs without
Tensor Cores; Volta SM 7.0/7.2 uses `m8n8k4` FP16 MMA and SM 7.2 `wmma` INT8). The table combines
documented rates and estimates from dense product specifications.

- [CUDA arithmetic throughput](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#throughput-of-native-arithmetic-instructions),
  [compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html),
  and [CUDA cores per SM](https://github.com/NVIDIA/cuda-samples/blob/master/Common/helper_cuda.h)
  provide the vector and architecture data. Integer widening uses the IMAD model.
- [Pascal](https://developer.nvidia.com/blog/mixed-precision-programming-cuda-8/),
  [Volta through Ampere](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html),
  [Xavier](https://developer.nvidia.com/blog/nvidia-jetson-agx-xavier-32-teraops-ai-robotics/),
  and [Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
  describe the older GPU paths. SM 88 has no populated coefficients.
- [Ada](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=30)
  and [Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
  document accumulation and per-SM throughput differences.
- [GeForce Blackwell](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47)
  and [RTX PRO Blackwell](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=47)
  supply the SM 120 comparison. The [GB10](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
  model estimates SM 121 rates from the same generation.
- [HGX](https://www.nvidia.com/en-us/data-center/hgx/),
  [GB300](https://www.nvidia.com/en-us/data-center/gb300-nvl72/),
  [Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/),
  and [Rubin](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
  provide the basis for recent data center and embedded estimates.

## Memory

Bandwidth uses decimal GB/s. The default streaming set is the larger of
128 MiB and three times the L2 capacity. Some tests allocate two buffers.
Use `--size-mib` to control the working set.

- `--suite copy` uses CUDA transfers for local device copies, pinned and
  pageable host transfers, and optional direct peer copies. It launches
  no benchmark SM kernels. The driver selects the transfer mechanism.
  The `engine` field identifies the API or kernel path used by the benchmark.
  CUDA events time pinned, device, and peer bandwidth. Host timing includes
  pageable staging. Four-byte copy latency always includes host synchronization.
- SM tests use [PTX memory loops](../src/cuda/memory.cu). Streaming reads use
  volatile 128-bit loads without a sum or sink store. Streaming writes reuse
  a per-thread pattern. Cache tests keep ordinary loads live with two XOR
  instructions per vector and a final checksum store. These tests depend on
  SM issue bandwidth and clock speed.
- L1 and L2 are cache targets. L1 repeatedly reads 16 KiB per block.
  L2 uses about half the cache and is primed before the latency test.
  Read bandwidth counts requested bytes. Hardware counters would be
  needed to measure actual cache hits or off-chip traffic.
- The CPU test uses one thread. GPU kernels also access device memory,
  mapped pinned host buffers, and host allocations with shared page tables
  where available. Peer tests require direct access to the other GPU.
- Load latency measures 16,384 dependent loads along a randomized cycle
  with a 128-byte stride. Each GPU load returns the next 64-bit address.
  Copy latency measures a synchronized four-byte
  transfer, including API overhead. Compare rows with the same `latency_kind`.
- Copies count payload once. Device-to-device copy theory halves the
  [memory bandwidth estimate](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#theoretical-bandwidth)
  to account for reading and writing. The PCIe model uses negotiated
  link speed, lane count, and encoding overhead. Missing telemetry or
  uncertain paths leave the modeled bandwidth blank.

## JSON reports

`--json` writes one object to stdout. Check the top-level `status` and each
row's status before using scores. Exit code 0 permits skipped paths, 1
indicates a partial or failed run, and 2 indicates invalid arguments.

In schema version 1, `device.fuse_values` contains the raw selector codes.
In V2 index order (0–14), the keys are `fmla16`, `dp`, `fmla32`, `ffma`,
`imla0` through `imla4`, `fp16`, `fp32`, `dfma`, `dmla`, `ctrl0`, and `ctrl1`.
Unavailable selectors are `null`. The optional `device.throttle_ctrl` is
`null` when unavailable. Otherwise `mask` (index 0) and `credit` (index 1)
are unsigned 32-bit values or `null` for a missing word.

Compute rows use the key `(unit, input, accumulator)`. The `rate_source`
identifies the selected RM channel, table lookup, or measured inference.
Check the implementation, PTX instruction, and build target when comparing
runs. Optional SASS comes from the compiled image. The clock, measured
throughput, and theoretical throughput arrays align by sample. The
`rate_check` object identifies the comparison basis, anchor, observed
ratio, and inferred fraction. Memory rows use `id`. Match the allocation
method, working set, and latency kind across runs.

```bash
jq '.compute[] | select(.input == "BF16" and .status == "ok") |
    {unit, accumulator, actual: .throughput.mean, efficiency_pct, sm_rate}' report.json
```
