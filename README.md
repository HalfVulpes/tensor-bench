# tensor-bench

A Linux command-line benchmark for NVIDIA GPUs. Measure dense CUDA and Tensor
Core instruction throughput, cache and memory bandwidth, transfer latency,
and peer-to-peer access. Each compute result identifies the input format,
accumulator, and instruction path.

![RTX 5090 compute benchmark](docs/rtx5090-compute.jpg)

## Build and run

Use CMake 3.22+, a C++17 compiler, CUDA Toolkit 12.8+ with NVCC, a compatible
driver, and a GPU with compute capability 7.5 or newer.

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
