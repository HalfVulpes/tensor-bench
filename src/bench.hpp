// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tb {

struct Options {
    int device = 0, peer = -1, warmup = 3, samples = 7, size_mib = 0;
    int duration_s = 60; // Total timed compute work. Zero selects fixed sample counts.
    std::string suite = "all", numa = "auto";
    bool json = false, details = false, matrix = false, help = false;
};
Options parse(int argc, char** argv);
extern const char* usage;

struct Numa {
    int node = -1;
    std::string source = "unknown", cpus, memory_policy = "unchanged";
    bool bound = false;
    std::vector<std::string> warnings;
};
struct IssueRates {
    int fmla16 = -1, fmla32 = -1;
    int dp = -1, ffma = -1;
    int imla0 = -1, imla1 = -1, imla2 = -1, imla3 = -1, imla4 = -1;
    int fp16 = -1, fp32 = -1, dfma = -1, dmla = -1, ctrl0 = -1, ctrl1 = -1;
    std::optional<uint32_t> throttle_mask{}, throttle_credit{};
};
struct Device {
    int index = -1, sm = 0, multiprocessors = 0, driver_api = 0, runtime = 0, toolkit = 0;
    uint64_t memory_bytes = 0, l2_bytes = 0;
    std::string name, pci_id, uuid, driver, link_speed, link_width;
    std::string architecture, pci_vendor_id, pci_device_id, pci_subsystem_vendor_id, pci_subsystem_id;
    std::string ecc, virtualization, vbios, memory_clock_source, tensor_profile;
    int cuda_cores = -1, tensor_cores = -1, nvml_cuda_cores = -1, memory_bus_bits = -1;
    int memory_clock_mhz = -1, memory_max_mhz = -1;
    int sm_reference_khz = -1;
    IssueRates issue_rates;
    int pcie_gen = -1, pcie_width = -1, pcie_max_gen = -1, pcie_max_width = -1;
    double memory_data_rate_gbps = 0, memory_bandwidth_gb_s = 0, pcie_bandwidth_gb_s = 0;
    bool integrated = false;
    bool ats = false;
    std::optional<bool> c2c;
};
struct Stats {
    std::vector<double> samples;
    double median() const;
    double mean() const;
    void add(double value);
};
struct Clocks {
    int sm_mhz = -1, memory_mhz = -1;
};
struct RateCheck {
    double scale = 0, expected = 0, ratio = 0, inferred = 0;
    std::string anchor, status;
    bool per_cycle = false;
};
struct Compute {
    Clocks clocks;
    std::string unit, input, accumulator, instruction, implementation;
    std::string kernel, image, build_sass;
    std::string library = "CUDA inline PTX", status = "ok", reason;
    std::string metric() const { return input.rfind("INT", 0) == 0 ? "TOPS" : "TFLOP/s"; }
    int blocks = 0, threads = 0, iterations = 0, chains = 0, unroll = 0, ops_per_thread_step = 0;
    uint64_t operations = 0;
    Stats throughput, elapsed_ms, kernel_ms;
    // Only explicit arithmetic PTX in the inner loop, counted across warps.
    int instructions_per_step = 1;
    uint64_t warp_instructions = 0;
    double ops_per_instruction = 0, peak_ops_per_sm_cycle = 0, efficiency_pct = 0;
    Stats sm_clock_mhz, theoretical, ginst_s, inst_per_sm_cycle, ops_per_sm_cycle;
    std::optional<double> clock_delta_mhz, clock_delta_pct;
    int sm_max_ops_per_sm_cycle = 0;
    double sm_rate = 0; // current / same-SM maximum, 0 = unavailable
    bool rate_limited() const { return sm_rate > 0 && sm_rate < 1; }
    std::string rate_source;
    RateCheck rate_check;
    std::string peak_basis;
};
struct Memory {
    Clocks clocks;
    std::string engine;
    std::string latency_kind;
    int read_passes = 0;
    std::string id, path, allocation, method;
    uint64_t bytes = 0;
    std::string status = "ok", reason;
    Stats read, write, copy, latency_ns, allocation_us;
    std::string peak_basis;
    double peak_gb_s = 0;
    int bandwidth_clock_mhz = -1;
    double efficiency(const Stats& values) const {
        return peak_gb_s > 0 && !values.samples.empty() ? 100 * values.median() / peak_gb_s : 0;
    }
};
struct Report {
    Options options;
    std::string backend, timestamp, cpu, os_kernel;
    Device device;
    Numa numa;
    std::string peer_pci_id;
    int peer_node = -1;
    std::vector<Compute> compute;
    std::vector<Memory> memory;
    bool failed() const;
};
struct Backend {
    virtual ~Backend() = default;
    virtual void run(Report& report) = 0;
};

template <class Measure>
Stats sample(const Options& options, Measure measure) {
    Stats result;
    for (int i = -options.warmup; i < options.samples; ++i) {
        const double value = measure();
        if (i >= 0) result.add(value);
    }
    return result;
}

void print_json(std::ostream&, const Report&);
void print_table(std::ostream&, const Report&, bool color);
void print_error(std::ostream&, const std::string&);
} // namespace tb
