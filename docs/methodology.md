# Measurement methods

## Reproducing a run

Use the same GPU, build targets, driver, working set, and timing options.
Record other GPU workloads and any power or clock settings. Device indices
follow `CUDA_VISIBLE_DEVICES`. All compute rates use the SM count visible
to the process, which can differ from the board's physical count.

```bash
./build/tensor-bench --suite compute --duration 60 --numa strict --json > report.json
./build/tensor-bench --suite memory --device 0 --peer 1 --numa strict
```

The second command requires two GPUs. Swap the device and peer to test
the reverse direction. The selected GPU executes the kernel.

- The default compute budget is 60 seconds of CUDA event time, split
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
eight times. A pilot run targets roughly 4 ms per sample.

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

One thread per block reads [clock64 and globaltimer](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-globaltimer)
around the loop. Each sample uses `1000 * sum(cycle deltas) / sum(ns deltas)`.
CUDA events include the final stores and exclude copying the timing buffer
to the host. Missing clocks or unknown coefficients leave Theory and Eff.
blank. A missing reference clock only affects the clock comparison.

For example, 170 SMs at 2800 MHz and 512 operations per SM per cycle
give 243.712 TFLOP/s. At 241.47 TFLOP/s, efficiency is 99.1%. A 2400 MHz
reference gives a clock change of +400 MHz (+16.7%).

### Issue rates and the independent throughput check

For a given SM version, input, and accumulator, `SM_RATE` is the current
rate divided by the highest corresponding rate in the [embedded table](../src/cuda/sm_rates.csv).
For example, the SM 120 BF16-to-FP32 entries are 512 and 1024 operations
per SM per cycle, so the lower rate is 1/2. The calculation applies this
factor once.

1. On SM 75, 86, 89, 120, and 121, the Linux backend attempts to query
   [NVIDIA's public Resource Manager interface](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gr.h).
   It matches the device by PCI address and creates temporary handles.
   It only requests information. The reported FMLA16 and FMLA32 selectors
   describe the driver's current state. They cannot establish permanent
   hardware fuse settings.
2. A recognized selector takes precedence. Zero means full rate.
   On SM 75, 86, and 89, codes 1 through 5 correspond to 1/2 through 1/32.
   For missing or unrecognized codes, including nonzero Blackwell codes,
   the program uses the product profile when available (`~`). Profiles
   depend on the CUDA device name and may misidentify unusual SKUs.
3. The benchmark compares measured speeds independently. An inferred
   fraction (`^`) fills missing labels only. It never changes Theory or Eff.
   A `!` beside Observed flags a conflict. A `?` means inconclusive.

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
vector FP32 rate as the reference. The nearest power-of-two fraction
from 1 to 1/32 is accepted within 20% relative error. These are heuristic
comparisons. They cannot detect uniform slowdowns or isolate hardware
limits from instruction costs and competing workloads.

### Rate table sources

The table holds dense operations per SM per cycle for vector (`v_`) and
tensor (`t_`) paths. A zero coefficient means unavailable. Historical rows
provide context. The kernels require SM 7.5 or newer. The table combines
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

- L1 and L2 are cache targets. L1 repeatedly reads 16 KiB per block.
  L2 uses about half the cache and is primed before the latency test.
  Read bandwidth counts requested bytes. Hardware counters would be
  needed to measure actual cache hits or off-chip traffic.
- The CPU test uses one thread. GPU kernels also access device memory,
  mapped pinned host buffers, and host allocations with shared page tables
  where available. Peer tests require direct access to the other GPU.
- Load latency measures 16,384 dependent loads along a randomized cycle
  with a 128-byte stride. Copy latency measures a synchronized four-byte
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

In schema version 1, compute rows use the key `(unit, input, accumulator)`.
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
