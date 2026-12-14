# tensor-bench

A Linux command-line benchmark for NVIDIA GPUs. Measure dense CUDA and Tensor
Core instruction throughput, cache and memory bandwidth, transfer latency,
and peer-to-peer access. Each compute result identifies the input format,
accumulator, and instruction path.

```text
tensor-bench  0.2.2   GPU 0   NVIDIA GeForce RTX 5090

GPU Architecture    Blackwell (sm_120)         SM Count            170
CUDA Cores          21760                      Tensor Cores        680
SM Reference        2467 MHz                   Reference source    cudaDevAttrClockRate
Fuse values (RM)    FMLA16=0  FMLA32=3         Tensor profile      geforce
                    DP=0  FFMA=0  IMLA0=0  IMLA1=3  IMLA2=3  IMLA3=0  IMLA4=3
Throttle (RM)       MASK=0x0

01   COMPUTE   mean dense INT TOPS / FP TFLOP/s   |   CUDA inline PTX   |   2 ops/MAC
Build-time SASS check   register-only arithmetic loops

Unit     Input       Acc     Avg MHz        vs Reference    Actual    Theory     Eff.    Ginst/s   I/SM/cyc   Rate limited   Observed
-------------------------------------------------------------------------------------------------------------------------------------
Vector   INT8        INT8*      2809     +342MHz(+13.9%)     53.16         -        -    1661.14     3.4784            n/a          -
         INT8        INT16*     2812     +345MHz(+14.0%)     52.64         -        -    1644.91     3.4410            n/a          -
         INT8        INT32      2827     +360MHz(+14.6%)    239.80    246.05    97.5%     936.70     1.9492     FALSE 1/1^     0.989x
         INT16       INT16*     2791     +324MHz(+13.1%)     52.09         -        -    1627.85     3.4312            n/a          -
         INT16       INT32      2826     +359MHz(+14.6%)     58.57     61.50    95.2%     915.20     1.9048     FALSE 1/1^     0.972x
         INT32       INT32      2827     +360MHz(+14.6%)     59.02     61.52    95.9%     922.19     1.9186     FALSE 1/1^     0.989x
         FP16        FP16       2827     +360MHz(+14.6%)    117.81    123.04    95.7%     920.38     1.9149     FALSE 1/1^     0.991x
         BF16        BF16       2821     +354MHz(+14.4%)    118.45    122.77    96.5%     925.42     1.9297     FALSE 1/1^     0.990x
         FP32        FP32       2819     +352MHz(+14.3%)    113.02    122.70    92.1%    1765.97     3.6844      FALSE 1/1     0.939x
         FP64        FP64       2828     +361MHz(+14.6%)     1.888     1.923    98.2%      29.50     0.0614     FALSE 1/1^     1.000x

Tensor   INT8        INT32      2827     +360MHz(+14.6%)    967.64    984.35    98.3%     118.12     0.2458      FALSE 1/1     0.999x
         FP16        FP32       2827     +360MHz(+14.6%)    242.19    246.10    98.4%      59.13     0.1230       TRUE 1/2     0.501x
         FP16        FP16       2827     +360MHz(+14.6%)    474.91    492.17    96.5%     115.94     0.2412      FALSE 1/1     1.000x
         BF16        FP32       2827     +360MHz(+14.6%)    243.87    246.10    99.1%      59.54     0.1239       TRUE 1/2     0.501x
         TF32        FP32       2827     +360MHz(+14.6%)    121.24    123.05    98.5%      59.20     0.1232       TRUE 1/2     0.501x
         FP8.E4M3    FP32       2827     +360MHz(+14.6%)    483.41    492.19    98.2%      59.01     0.1228       TRUE 1/2     0.501x
         FP8.E4M3    FP16       2827     +360MHz(+14.6%)    969.36    984.35    98.5%     118.33     0.2462      FALSE 1/1     1.000x
         FP8.E5M2    FP32       2827     +360MHz(+14.6%)    487.55    492.19    99.1%      59.52     0.1238       TRUE 1/2     0.501x
         FP8.E5M2    FP16       2827     +360MHz(+14.6%)    979.05    984.35    99.5%     119.51     0.2487      FALSE 1/1     1.000x
         FP6.E3M2    FP32       2827     +360MHz(+14.6%)    490.41    492.19    99.6%      59.86     0.1245       TRUE 1/2     0.501x
         FP6.E3M2    FP16       2827     +360MHz(+14.6%)    490.47    492.20    99.6%      59.87     0.1246       TRUE 1/2     0.501x
         FP6.E2M3    FP32       2827     +360MHz(+14.6%)    490.57    492.20    99.7%      59.88     0.1246       TRUE 1/2     0.501x
         FP6.E2M3    FP16       2827     +360MHz(+14.6%)    484.93    492.19    98.5%      59.20     0.1232       TRUE 1/2     0.501x
         FP4.E2M1    FP32       2827     +360MHz(+14.6%)    488.84    492.19    99.3%      59.67     0.1241       TRUE 1/2     0.501x
         FP4.E2M1    FP16       2827     +360MHz(+14.6%)    477.92    492.19    97.1%      58.34     0.1214       TRUE 1/2     0.501x
         MXFP8.E4M3  FP32       2827     +360MHz(+14.6%)    953.49    984.29    96.9%     116.39     0.2422     FALSE 1/1~     0.993x
         MXFP8.E5M2  FP32       2827     +360MHz(+14.6%)    971.71    984.29    98.7%     118.62     0.2468     FALSE 1/1~     0.993x
         MXFP6.E3M2  FP32       2827     +360MHz(+14.6%)    489.52    492.19    99.5%      59.76     0.1243       TRUE 1/2     0.500x
         MXFP6.E2M3  FP32       2827     +360MHz(+14.6%)    489.41    492.19    99.4%      59.74     0.1243       TRUE 1/2     0.500x
         MXFP4       FP32       2827     +360MHz(+14.6%)    1943.9    1968.7    98.7%     118.65     0.2469     FALSE 1/1~     0.993x
         NVFP4       FP32       2827     +360MHz(+14.6%)    1943.8    1968.7    98.7%     118.64     0.2468     FALSE 1/1~     0.993x
```

## Build and run

Use CMake 3.22+, a C++17 compiler, CUDA Toolkit 12.0+ with NVCC (CUDA 12.0–12.9
to build native SM 5.0–7.2 kernels; CUDA 12.8+ for Blackwell; CUDA 13.0+ targets SM 7.5+),
a compatible driver, and a GPU with compute capability 5.0 or newer (vector-only on
GPUs without Tensor Cores; Volta SM 7.0/7.2 uses `m8n8k4` Tensor Cores).

```bash
git clone https://github.com/HalfVulpes/tensor-bench.git
cd tensor-bench
./make.sh build
./build/tensor-bench --quick
```

A default run splits **60 seconds** of timed compute work across supported
kernels. Warm-up, validation, and memory tests take additional time.
`--quick` uses one warm-up and three samples per test.

```bash
./build/tensor-bench --suite info
./build/tensor-bench --suite compute --duration 10 --details
./build/tensor-bench --suite copy --quick
./build/tensor-bench --suite memory --device 0 --size-mib 512
./build/tensor-bench --quick --json > report.json
```

Use `--help` for all options. To shorten compilation, target one architecture
with `./make.sh build -DTB_CUDA_ARCHS=120a` (RTX 5090 example). CMake caches
this choice. With Python 3, `cuobjdump`, and `cu++filt`, the build checks the
generated SASS for unexpected memory accesses and arithmetic counts.

## Read the results

- **Actual** is mean throughput in TFLOP/s or TOPS. Each multiply-add counts
  as two operations. The timer brackets the hand-written PTX loop, excluding
  operand loading and result stores.
- **Theory** uses the mean in-kernel SM clock. **Eff.** is Actual divided by
  Theory. **vs Reference** shows the clock change from `cudaDevAttrClockRate`.
- **Rate limited** shows the issue-rate fraction. A trailing `~` marks a
  product-table estimate and `^` marks a throughput estimate. **Observed**
  compares normalized measurements. A `!` flags disagreement.
- **Memory** reports medians by engine. Use `--suite copy` for CUDA transfers
  without benchmark kernels. `--suite memory` also measures SM-issued loads,
  stores, cache access, pointer chasing, and host memory.

See [measurement methods](docs/methodology.md) and the [SM rate table](src/cuda/sm_rates.csv).
Review the GPU UUID, PCI addresses, and host details before sharing a JSON report.

## Test

```bash
./make.sh test
./build/tensor-bench --quick --json | python3 tests/gpu.py
```

The second command needs a GPU. To run just the CPU tests without CUDA,
use `TB_BUILD_DIR=build-core ./make.sh configure -DTB_CUDA=OFF` followed by
`TB_BUILD_DIR=build-core ./make.sh test`.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for third-party attribution.
