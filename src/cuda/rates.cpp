// SPDX-License-Identifier: Apache-2.0
#include "rates.hpp"
#include <sstream>

namespace tb::cuda {
namespace {
// Dense ops per SM per cycle for each product profile.
// Column order matches sm_rates.csv. Zero means no usable coefficient.
struct Chip {
    int sm;
    const char *name, *profile;
    int cuda_cores, tensor_cores;
    int fp32, fp64, fp16, bf16, imad, dp4a;
    int tensor64, tf32, half16, half32, bf32, int8, int4, fp8_16, fp8_32, fp6_32, mxfp8, nvfp4;
};
constexpr Chip chips[] = {
#include "sm_rates.inc"
};

const Chip* chip_for(int sm) {
    if (sm == 101) sm = 110; // Thor was renumbered in CUDA 13.
    for (const auto& chip : chips)
        if (chip.sm == sm) return &chip;
    return nullptr;
}

std::string profile(const Device& d) {
    switch (d.sm) {
        case 50: case 52: case 53:
        case 60: case 61: case 62: return "none";
        case 70: case 80: case 90: case 100: case 103: case 107: return "datacenter";
        case 72: case 87: case 101: case 110: return "embedded";
        case 121: return "gb10";
    }
    const auto& name = d.name;
    if (d.sm == 75 && (name == "NVIDIA T4" || name.find("Tesla T4") != std::string::npos))
        return "professional";
    if (d.sm == 75 && (name.find("GTX") != std::string::npos ||
        name.find("Quadro T") != std::string::npos || name == "NVIDIA T400" ||
        name == "NVIDIA T500" || name == "NVIDIA T600" || name == "NVIDIA T1000" ||
        name == "NVIDIA T1200" || name == "NVIDIA T2000"))
        return "none";
    if (name.find("TITAN") != std::string::npos) return "unknown";
    if (name.find("GeForce") != std::string::npos) return "geforce";
    if (name.find("RTX") != std::string::npos || name.find("Quadro") != std::string::npos ||
        name.find("NVIDIA L4") != std::string::npos ||
        name.find("NVIDIA A") != std::string::npos)
        return "professional";
    return "unknown";
}

int vector_ops(const Chip& chip, const std::string& op) {
    if (op == "F32") return chip.fp32;
    if (op == "F64") return chip.fp64;
    if (op == "F16") return chip.fp16;
    if (op == "BF16") return chip.bf16;
    if (op == "I32" || op == "I16") return chip.imad;
    if (op == "I8Dot") return chip.dp4a;
    return 0;
}

struct Selector {
    int code = -1;
    const char* source = "";
};

int issue_divisor(int sm, int code) {
    if (code == 0) return 1;
    if (sm < 120 && code >= 1 && code <= 5) return 1 << code;
    // GB202 measurements put code 3 at half issue. Other nonzero SM 12.x
    // encodings have no validated divisor.
    if ((sm == 120 || sm == 121) && code == 3) return 2;
    return 0;
}

// Apply the divisor to the full same-SM peak, never to a reduced SKU rate.
int issue_ops(const Chip& chip, const Device& d, Compute& c, int Chip::*column, Selector selector) {
    if (!has_tensor_rate_selector(d.sm)) return chip.*column;
    int maximum = 0, current = 0;
    bool uniform = true;
    for (const auto& row : chips) {
        if (row.sm != chip.sm) continue;
        maximum = std::max(maximum, row.*column);
        if (row.*column != chip.*column) uniform = false;
        if (row.profile == d.tensor_profile) current = row.*column;
    }
    if (!maximum) return 0;
    c.sm_max_ops_per_sm_cycle = maximum;
    if (int divisor = issue_divisor(d.sm, selector.code)) {
        c.rate_source = selector.source;
        current = maximum / divisor;
    } else {
        // Single-profile ("all") SMs and paths common to every SKU need no
        // name match. Variable rates still require a known product profile.
        if (uniform) current = maximum;
        if (!current) {
            c.rate_source = "unknown SM product rate";
            return 0;
        }
        c.rate_source = "same-SM table";
    }
    c.sm_rate = double(current) / maximum;
    return current;
}

int tensor_ops(const Chip& chip, const Device& d, Compute& c) {
    if (d.tensor_profile == "none") return 0;
    const auto& in = c.input;
    const auto& acc = c.accumulator;
    const auto& r = d.issue_rates;
    const Selector fmla16{r.fmla16, "RM FMLA16"}, fmla32{r.fmla32, "RM FMLA32"};
    const Selector imla0{r.imla0, "RM IMLA0"}, imla2{r.imla2, "RM IMLA2"}, imla4{r.imla4, "RM IMLA4"};
    auto issue = [&](int Chip::*column, Selector selector = {}) {
        return issue_ops(chip, d, c, column, selector);
    };
    if (acc == "INT32") {
        if (in == "INT8") return issue(&Chip::int8, imla0);
        if (in == "INT4") return issue(&Chip::int4, imla0);
    }
    if (in == "FP64" && acc == "FP64") return issue(&Chip::tensor64, {r.dp, "RM DP"});
    if (in == "FP16" && acc == "FP16") return issue(&Chip::half16, fmla16);
    if (acc == "FP32") {
        if (in == "FP16") return issue(&Chip::half32, fmla32);
        if (in == "BF16") return issue(&Chip::bf32, fmla32);
        if (in == "TF32") return issue(&Chip::tf32, r.imla4 < 0 ? fmla32 : imla4);
    }
    if (in == "FP8.E4M3" || in == "FP8.E5M2") {
        if (acc == "FP16") return issue(&Chip::fp8_16, r.imla0 < 0 ? fmla16 : imla0);
        if (acc == "FP32") return issue(&Chip::fp8_32, r.imla2 < 0 ? fmla32 : imla2);
    }
    const bool fp6 = in == "FP6.E3M2" || in == "FP6.E2M3";
    if (d.sm == 120 || d.sm == 121) {
        // Unscaled FP6 and padded E2M1 share the K=32 IMLA1 peak with MXFP6.
        const bool mx6 = in == "MXFP6.E3M2" || in == "MXFP6.E2M3";
        const bool unscaled = (fp6 || in == "FP4.E2M1") && (acc == "FP16" || acc == "FP32");
        if (unscaled || (mx6 && acc == "FP32"))
            return issue(&Chip::fp6_32, {r.imla1, "RM IMLA1"});
        // No validated selector for these full-rate block-scaled paths.
        if (acc == "FP32" && (in == "MXFP8.E4M3" || in == "MXFP8.E5M2"))
            return issue(&Chip::mxfp8);
        if (acc == "FP32" && (in == "MXFP4" || in == "NVFP4"))
            return issue(&Chip::nvfp4);
    } else if (acc == "FP32") {
        if (fp6) return chip.fp6_32;
        if (in == "NVFP4") return chip.nvfp4;
    }
    return 0;
}

// Relative work at full issue, in units of FP16 Tensor or FP32 Vector.
// Do not use the selected SKU's FP32-accumulate rate here: that would
// bake the limit we want to check into the observation.
double comparison_scale(const Chip* chip, const Compute& c) {
    if (c.unit == "vector")
        return chip && chip->fp32 ? double(vector_ops(*chip, c.kernel)) / chip->fp32 : 0;
    const auto& in = c.input;
    if (in == "TF32") return 0.5;
    if (in == "FP16" || in == "BF16") return 1;
    if (in == "FP64") return chip && chip->half16 ? double(chip->tensor64) / chip->half16 : 0;
    // k32 f8f6f4 operands use an 8-bit slot even for padded E2M1.
    if (in == "INT8" || in.rfind("FP8.", 0) == 0 || in.rfind("FP6.", 0) == 0 ||
        in == "FP4.E2M1" || in.rfind("MXFP8.", 0) == 0 || in.rfind("MXFP6.", 0) == 0)
        return 2;
    if (in == "INT4" || in == "MXFP4" || in == "NVFP4") return 4;
    return 0;
}

double inferred_rate(double ratio) {
    // Leave gaps between bands. A noisy or intermediate result is inconclusive.
    for (double rate = 1; rate >= 1.0 / 32; rate /= 2)
        if (ratio >= 0.8 * rate && ratio <= 1.2 * rate) return rate;
    return 0;
}

constexpr double link_gt_s[] = {0, 2.5, 5, 8, 16, 32, 64};
} // namespace

int pcie_generation(const std::string& speed) {
    std::istringstream line(speed);
    double gt;
    if (!(line >> gt)) return -1;
    for (int g = 1; g <= 6; ++g) if (gt == link_gt_s[g]) return g;
    return -1;
}

void describe_device(Device& d) {
    d.tensor_profile = profile(d);
    const auto* chip = chip_for(d.sm);
    if (!chip) return;
    d.architecture = chip->name;
    if (d.multiprocessors > 0 && chip->cuda_cores > 0) {
        d.cuda_cores = d.multiprocessors * chip->cuda_cores;
        d.tensor_cores = d.tensor_profile == "none" ? 0 : d.multiprocessors * chip->tensor_cores;
    }
}

void bandwidth_limits(Device& d) {
    if (d.memory_clock_mhz > 0 && !d.integrated) {
        d.memory_data_rate_gbps = d.memory_clock_mhz * 0.002;
        if (d.memory_bus_bits > 0)
            d.memory_bandwidth_gb_s = d.memory_data_rate_gbps * d.memory_bus_bits / 8;
    }
    int g = d.pcie_gen;
    if (g >= 1 && g <= 5 && d.pcie_width > 0)
        d.pcie_bandwidth_gb_s = link_gt_s[g] * (g <= 2 ? 0.8 : 128.0/130) * d.pcie_width / 8;
}

void compute_rates(const Device& d, Compute& c) {
    if (c.status != "ok" || c.elapsed_ms.samples.empty()) return;
    c.warp_instructions = uint64_t(c.blocks) * c.threads / 32 * c.iterations *
                          c.unroll * c.chains * c.instructions_per_step;
    if (!c.warp_instructions || !c.operations) throw std::logic_error("invalid instruction count");
    c.ops_per_instruction = double(c.operations) / c.warp_instructions;
    for (double ms : c.elapsed_ms.samples) {
        c.throughput.add(c.operations / (ms * 1e9));
        c.ginst_s.add(c.warp_instructions / (ms * 1e6));
    }
    // Only compare clocks collected alongside all the timed samples.
    if (c.sm_clock_mhz.samples.size() != c.elapsed_ms.samples.size()) c.sm_clock_mhz.samples.clear();
    if (!c.sm_clock_mhz.samples.empty() && d.sm_reference_khz > 0) {
        const double reference_mhz = d.sm_reference_khz / 1000.0;
        c.clock_delta_mhz = c.sm_clock_mhz.mean() - reference_mhz;
        c.clock_delta_pct = 100 * *c.clock_delta_mhz / reference_mhz;
    }
    if (d.multiprocessors > 0 && !c.sm_clock_mhz.samples.empty()) {
        for (size_t i = 0; i < c.elapsed_ms.samples.size(); ++i) {
            double cycles_per_us = d.multiprocessors * c.sm_clock_mhz.samples[i];
            c.inst_per_sm_cycle.add(c.ginst_s.samples[i] * 1e3 / cycles_per_us);
            c.ops_per_sm_cycle.add(c.throughput.samples[i] * 1e6 / cycles_per_us);
        }
    }
    const auto* chip = chip_for(d.sm);
    if (c.implementation == "emulated") {
        c.peak_basis = "no native narrow MAC";
        return;
    }
    if (chip && c.unit == "vector") {
        // Vector FP64 already includes the SM's architectural FP64 width.
        if (c.kernel == "F32" && d.issue_rates.ffma >= 0)
            c.peak_ops_per_sm_cycle = issue_ops(*chip, d, c, &Chip::fp32, {d.issue_rates.ffma, "RM FFMA"});
        else c.peak_ops_per_sm_cycle = vector_ops(*chip, c.kernel);
    }
    if (chip && c.unit == "tensor") c.peak_ops_per_sm_cycle = tensor_ops(*chip, d, c);
    if (!c.peak_ops_per_sm_cycle) c.peak_basis = "no validated dense rate for this path";
    else if (c.sm_clock_mhz.samples.empty()) c.peak_basis = "in-kernel SM clock unavailable";
    else if (d.multiprocessors <= 0) c.peak_basis = "SM count unavailable";
    else {
        if (c.kernel == "I8Dot" || c.kernel == "I16") c.peak_basis = "integer pipeline model";
        else c.peak_basis = c.unit == "vector" ? "SM arithmetic" : "dense tensor " + d.tensor_profile;
        const double per_mhz = c.peak_ops_per_sm_cycle * d.multiprocessors / 1e6;
        for (double mhz : c.sm_clock_mhz.samples) c.theoretical.add(per_mhz * mhz);
        // mean(theory) = mean(in-kernel MHz) x per_mhz. Match the numerator's sample set.
        c.efficiency_pct = 100 * c.throughput.mean() / (per_mhz * c.sm_clock_mhz.mean());
    }
}

void cross_check_rates(Report& report) {
    const auto* chip = chip_for(report.device.sm);
    for (const char* unit : {"tensor", "vector"}) {
        struct Entry { Compute* row; double actual, normalized; };
        std::vector<Entry> rows;
        bool per_cycle = true;
        for (auto& row : report.compute) {
            if (row.unit != unit) continue;
            if (row.rate_check.status == "inferred") {
                row.sm_rate = 0;
                row.rate_source.clear();
            }
            row.rate_check = {};
            if (row.status != "ok" || row.implementation == "emulated" ||
                row.throughput.samples.empty()) continue;
            row.rate_check.scale = comparison_scale(chip, row);
            if (!row.rate_check.scale) continue;
            rows.push_back({&row, row.throughput.median(), 0});
            if (row.ops_per_sm_cycle.samples.size() != row.throughput.samples.size()) per_cycle = false;
        }
        if (rows.size() < 2) continue;

        // Take the maximum across normalized row medians, never across raw
        // samples. Use one clock basis for the entire comparison group.
        double best = 0;
        std::string anchor;
        for (auto& [row, actual, normalized] : rows) {
            normalized = (per_cycle ? row->ops_per_sm_cycle.median() : actual) / row->rate_check.scale;
            if (normalized > best) {
                best = normalized;
                anchor = row->input + "->" + row->accumulator;
            }
        }
        if (best <= 0) continue;
        for (const auto& [row, actual, normalized] : rows) {
            auto& check = row->rate_check;
            check.anchor = anchor;
            check.per_cycle = per_cycle;
            check.ratio = normalized / best;
            check.expected = actual / check.ratio;
            check.inferred = inferred_rate(check.ratio);
            if (!check.inferred) {
                check.status = "inconclusive";
            } else if (row->sm_rate > 0) {
                check.status = row->sm_rate == check.inferred ? "match" : "conflict";
            } else {
                // A measured ratio can fill an empty label, never change
                // a hardware coefficient, theoretical throughput or efficiency.
                row->sm_rate = check.inferred;
                row->rate_source = "measured ratio";
                check.status = "inferred";
            }
        }
    }
}

void memory_rates(const Device& d, Memory& m) {
    if (m.status != "ok" || d.integrated) return;
    if (m.id == "device" || m.id == "d2d") {
        if (!d.l2_bytes || m.bytes <= 2 * d.l2_bytes || d.memory_bus_bits <= 0 ||
            m.bandwidth_clock_mhz <= 0) return;
        // D2D counts payload once. A copy reads and writes each byte.
        m.peak_gb_s = m.bandwidth_clock_mhz * 0.002 * d.memory_bus_bits / 8;
        if (m.id == "d2d") m.peak_gb_s /= 2;
        m.peak_basis = m.id == "d2d" ? "DDR read + write" : "DDR bus";
    } else if (!d.ats && !d.c2c.value_or(false) && d.pcie_bandwidth_gb_s > 0 &&
               (m.id.rfind("h2d_", 0) == 0 || m.id.rfind("d2h_", 0) == 0 || m.id == "mapped")) {
        m.peak_gb_s = d.pcie_bandwidth_gb_s;
        m.peak_basis = "PCIe one-way after line coding";
    }
}
} // namespace tb::cuda
