// SPDX-License-Identifier: Apache-2.0
#include "bench.hpp"
#include <charconv>
#include <numeric>
#include <string_view>

namespace tb {
const char* usage = R"(tensor-bench  v)" TB_VERSION R"(  |  Linux + NVIDIA CUDA

Usage: tensor-bench [options]

  --device N           CUDA visible device index (default 0)
  --peer N             Also measure direct access to GPU N from the selected GPU
  --suite NAME         all, compute, memory, copy (no benchmark SM kernels), or info
  --numa MODE          auto, strict or off (default auto)
  --size-mib N         Streaming working set, 1..4096 MiB (default auto)
  --warmup N           Discard 0..100 warm-up runs (default 3)
  --duration N         Total compute time, 0..3600 seconds (default 60, 0 for count only)
  --samples N          Fixed count, 1..1000 (default 7), minimum with explicit --duration
  --quick              Use 1 warm-up and 3 samples without the default 60 s budget
  --matrix             Use the input x accumulator grid instead of the rate table
  --details            Include exact compute instructions and memory methods
  --json               Write one JSON object to stdout
  -h, --help           Show this message
)";

Options parse(int argc, char** argv) {
    Options o;
    bool quick = false, warmup = false, samples = false, duration = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        auto number = [&](int lo, int hi) {
            const auto s = value();
            int n = 0;
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
            if (ec != std::errc() || end != s.data() + s.size() || n < lo || n > hi)
                throw std::invalid_argument(arg + " expects an integer in [" +
                                            std::to_string(lo) + ", " + std::to_string(hi) + "]");
            return n;
        };
        if (arg == "--device") o.device = number(0, 65535);
        else if (arg == "--peer") o.peer = number(0, 65535);
        else if (arg == "--size-mib") o.size_mib = number(1, 4096);
        else if (arg == "--warmup") { o.warmup = number(0, 100); warmup = true; }
        else if (arg == "--samples") { o.samples = number(1, 1000); samples = true; }
        else if (arg == "--duration") { o.duration_s = number(0, 3600); duration = true; }
        else if (arg == "--quick") quick = true;
        else if (arg == "--json") o.json = true;
        else if (arg == "--details") o.details = true;
        else if (arg == "--matrix") o.matrix = true;
        else if (arg == "--help" || arg == "-h") o.help = true;
        else if (arg == "--suite") o.suite = value();
        else if (arg == "--numa") o.numa = value();
        else throw std::invalid_argument("unknown option " + arg);
    }
    if (quick && !warmup) o.warmup = 1;
    if (quick && !samples) o.samples = 3;
    if (!duration && (quick || samples)) o.duration_s = 0;
    if (o.suite != "compute" && o.suite != "memory" && o.suite != "copy" &&
        o.suite != "all" && o.suite != "info")
        throw std::invalid_argument("--suite expects all, compute, memory, copy or info");
    if (o.numa != "auto" && o.numa != "strict" && o.numa != "off")
        throw std::invalid_argument("--numa expects auto, strict or off");
    if (o.peer == o.device) throw std::invalid_argument("--peer must differ from --device");
    if (o.peer >= 0 && (o.suite == "compute" || o.suite == "info"))
        throw std::invalid_argument("--peer requires a memory benchmark");
    return o;
}

double Stats::mean() const {
    if (samples.empty()) throw std::logic_error("no samples");
    return std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
}
double Stats::median() const {
    if (samples.empty()) throw std::logic_error("no samples");
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    return (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2;
}
void Stats::add(double value) {
    if (!std::isfinite(value) || value <= 0)
        throw std::runtime_error("non-positive or non-finite measurement");
    samples.push_back(value);
}
bool Report::failed() const {
    auto error = [](const auto& row) { return row.status == "error"; };
    return std::any_of(compute.begin(), compute.end(), error)
        || std::any_of(memory.begin(), memory.end(), error);
}
} // namespace tb
