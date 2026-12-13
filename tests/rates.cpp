// SPDX-License-Identifier: Apache-2.0
#include "cuda/rates.hpp"
#include <iostream>
#include <sstream>

using namespace tb;
using namespace tb::cuda;
#define REQUIRE(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

namespace {
bool near(double a, double b) { return std::abs(a-b) < 1e-7; }

Device device(int sm, const std::string& name = "") {
    Device d;
    d.name = name;
    d.sm = sm;
    d.multiprocessors = 80;
    d.sm_reference_khz = 2400000;
    describe_device(d);
    return d;
}

Compute synthetic(const Device& d, std::string input, int per_thread, std::string acc = "FP32",
                  std::string kernel = "", bool clock_available = true) {
    Compute c;
    c.unit = kernel.empty() ? "tensor" : "vector";
    c.input = input;
    c.accumulator = acc;
    c.kernel = kernel;
    c.blocks = 80;
    c.threads = 128;
    c.iterations = 4096;
    c.chains = 4;
    c.unroll = 8;
    c.ops_per_thread_step = per_thread;
    if (kernel == "Narrow8") {
        c.instructions_per_step = 2;
        c.implementation = "emulated";
    }
    c.operations = uint64_t(c.blocks) * c.threads * c.iterations * c.chains * c.unroll * per_thread;
    c.elapsed_ms.samples = {1.0, 1.25, 0.625};
    // A stale NVML snapshot must never be used as the effective SM clock.
    c.clocks.sm_mhz = 750;
    // Mean 2800 MHz, median 2600 MHz, CUDA reference usually 2400 MHz.
    if (clock_available) c.sm_clock_mhz.samples = {2500, 2600, 3300};
    compute_rates(d, c);
    return c;
}

void test_rates() {
    auto pro = device(89, "NVIDIA RTX 5000 Ada Generation");
    REQUIRE(pro.architecture == "Ada Lovelace");
    REQUIRE(pro.cuda_cores == 10240 && pro.tensor_cores == 320);
    auto fp16 = synthetic(pro, "FP16", 128);
    auto tf32 = synthetic(pro, "TF32", 64);
    REQUIRE(near(fp16.sm_clock_mhz.mean(), 2800) && near(fp16.sm_clock_mhz.median(), 2600));
    REQUIRE(near(*fp16.clock_delta_mhz, 400) && near(*fp16.clock_delta_pct, 100.0 / 6));
    REQUIRE(near(fp16.theoretical.mean(), 229.376));
    REQUIRE(near(tf32.theoretical.mean(), 114.688));
    REQUIRE(near(tf32.theoretical.samples[0], 102.4) && near(tf32.theoretical.samples[2], 135.168));
    REQUIRE(near(fp16.efficiency_pct, 100 * fp16.throughput.mean() / 229.376));
    REQUIRE(fp16.ops_per_instruction == 4096 && tf32.ops_per_instruction == 2048);
    REQUIRE(fp16.warp_instructions == 41943040);
    REQUIRE(near(fp16.ginst_s.median(), 41.94304));
    REQUIRE(near(tf32.ginst_s.median(), fp16.ginst_s.median()));
    REQUIRE(near(tf32.inst_per_sm_cycle.median(), 0.2097152));
    REQUIRE(near(tf32.ops_per_sm_cycle.median(), 0.2097152 * 2048));
    REQUIRE(near(synthetic(pro, "FP8.E4M3", 256).theoretical.mean(), 458.752));
    REQUIRE(near(synthetic(pro, "INT4", 512, "INT32").theoretical.mean(), 917.504));

    auto gaming = device(89, "NVIDIA GeForce RTX 4090");
    auto half = synthetic(gaming, "FP16", 128);
    REQUIRE(near(half.theoretical.mean(), 114.688));
    REQUIRE(half.efficiency_pct > 100);
    REQUIRE(half.rate_source == "same-SM table" && half.sm_rate == 0.5);
    REQUIRE(near(synthetic(gaming, "FP16", 128, "FP16").theoretical.mean(), 229.376));
    auto dp4a = synthetic(gaming, "INT8", 8, "INT32", "I8Dot");
    REQUIRE(dp4a.ops_per_instruction == 256);
    REQUIRE(near(dp4a.theoretical.mean(), 114.688));
    auto narrow = synthetic(pro, "INT8", 2, "INT8", "Narrow8");
    REQUIRE(narrow.warp_instructions == dp4a.warp_instructions * 2);
    REQUIRE(narrow.ops_per_instruction == 32 && narrow.efficiency_pct == 0);
    auto unknown = synthetic(device(89, "unidentified GPU"), "FP16", 128);
    REQUIRE(unknown.theoretical.samples.empty() && !unknown.ginst_s.samples.empty());
    auto no_clock = synthetic(pro, "FP16", 128, "FP32", "", false);
    REQUIRE(no_clock.theoretical.samples.empty() && no_clock.efficiency_pct == 0);
    REQUIRE(!no_clock.clock_delta_mhz && !no_clock.clock_delta_pct);
    REQUIRE(no_clock.inst_per_sm_cycle.samples.empty() && no_clock.throughput.median() > 0);
    auto missing = pro;
    missing.sm_reference_khz = -1;
    auto no_ref = synthetic(missing, "FP16", 128);
    REQUIRE(near(no_ref.theoretical.mean(), 229.376) && no_ref.efficiency_pct == fp16.efficiency_pct);
    REQUIRE(!no_ref.clock_delta_mhz && !no_ref.clock_delta_pct);
    REQUIRE(no_ref.peak_ops_per_sm_cycle == 1024 && !no_ref.inst_per_sm_cycle.samples.empty());
    missing.sm_reference_khz = 3000000;
    auto below = synthetic(missing, "FP16", 128);
    REQUIRE(near(*below.clock_delta_mhz, -200) && near(*below.clock_delta_pct, -100.0 / 15));
    missing.sm_reference_khz = 2800000;
    auto equal = synthetic(missing, "FP16", 128);
    REQUIRE(equal.clock_delta_pct && *equal.clock_delta_pct == 0);

    Report r;
    r.device = pro;
    r.compute = {tf32, narrow, below, equal};
    std::ostringstream out;
    print_table(out, r, false);
    for (auto s : {"Ginst/s", "I/SM/cyc", "114.69", "+400MHz(+16.7%)", "-200MHz(-6.7%)", "+0MHz(+0.0%)", "GPU Architecture", "PCI Device ID", "SM Count"})
        REQUIRE(out.str().find(s) != std::string::npos);
    r.options.matrix = true;
    std::ostringstream grid;
    print_table(grid, r, false);
    REQUIRE(grid.str().find("Ginst/s") == std::string::npos);
    REQUIRE(grid.str().find("TF32") != std::string::npos);
}

void test_architectures() {
    for (auto sm : {60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 103, 107, 110, 120, 121}) {
        auto d = device(sm);
        auto fp32 = synthetic(d, "FP32", 2, "FP32", "F32");
        REQUIRE(!d.architecture.empty() && d.cuda_cores > 0);
        REQUIRE(fp32.peak_ops_per_sm_cycle * d.multiprocessors == d.cuda_cores * 2);
    }
    REQUIRE(device(60).tensor_cores == 0);
    REQUIRE(synthetic(device(61), "FP16", 4, "FP16", "F16").peak_ops_per_sm_cycle == 4);
    REQUIRE(synthetic(device(62), "FP16", 4, "FP16", "F16").peak_ops_per_sm_cycle == 512);
    REQUIRE(synthetic(device(70), "FP16", 128).peak_ops_per_sm_cycle == 1024);
    REQUIRE(synthetic(device(72), "INT8", 256, "INT32").peak_ops_per_sm_cycle == 2048);
    REQUIRE(synthetic(device(75, "Tesla T4"), "BF16", 128).theoretical.samples.empty());
    REQUIRE(synthetic(device(75, "GeForce GTX 1660"), "FP16", 128).theoretical.samples.empty());
    REQUIRE(synthetic(device(80), "BF16", 128).peak_ops_per_sm_cycle == 2048);
    REQUIRE(synthetic(device(87), "INT8", 256, "INT32").peak_ops_per_sm_cycle == 4096);
    REQUIRE(synthetic(device(90), "FP64", 16, "FP64").peak_ops_per_sm_cycle == 256);
    REQUIRE(synthetic(device(100), "FP64", 16, "FP64").peak_ops_per_sm_cycle == 128);
    REQUIRE(synthetic(device(103), "FP64", 16, "FP64").theoretical.samples.empty());
    REQUIRE(synthetic(device(103), "NVFP4", 512).peak_ops_per_sm_cycle == 49152);
    REQUIRE(synthetic(device(110), "BF16", 128).peak_ops_per_sm_cycle == 8192);
    REQUIRE(synthetic(device(121), "FP8.E5M2", 256).peak_ops_per_sm_cycle == 2048);
    for (int sm : {88, 999}) REQUIRE(synthetic(device(sm), "FP32", 2, "FP32", "F32").theoretical.samples.empty());
}

void test_issue_rates() {
    for (int sm : {75, 86, 89}) {
        auto d = device(sm, "NVIDIA GeForce RTX");
        auto fallback = synthetic(d, "FP16", 128);
        REQUIRE(fallback.sm_max_ops_per_sm_cycle == 1024 && fallback.sm_rate == 0.5);
        REQUIRE(fallback.peak_ops_per_sm_cycle == 512 && fallback.rate_source == "same-SM table");
        d.issue_rates = {0, 1};
        REQUIRE(synthetic(d, "FP16", 128).peak_ops_per_sm_cycle == 512);
        REQUIRE(synthetic(d, "FP16", 128, "FP16").sm_rate == 1);
        d.issue_rates.fmla32 = 0;
        auto full = synthetic(d, "FP16", 128);
        REQUIRE(full.peak_ops_per_sm_cycle == 1024 && full.sm_rate == 1);
        REQUIRE(full.rate_source == "RM FMLA32");
    }
    auto pro = device(86, "NVIDIA RTX A6000");
    pro.issue_rates = {0, 1};
    REQUIRE(synthetic(pro, "BF16", 128).sm_rate == 0.5);
    REQUIRE(synthetic(pro, "TF32", 64).peak_ops_per_sm_cycle == 256);
    pro.issue_rates.fmla32 = 2;
    REQUIRE(synthetic(pro, "BF16", 128).sm_rate == 0.25);

    auto d = device(120, "NVIDIA GeForce RTX 5090");
    d.multiprocessors = 170;
    d.sm_reference_khz = 2467000;
    describe_device(d);
    auto ref = device(120, "NVIDIA RTX PRO 6000 Blackwell");
    auto pro_bf16 = synthetic(ref, "BF16", 128);
    auto stock = synthetic(d, "BF16", 128);
    REQUIRE(pro_bf16.sm_max_ops_per_sm_cycle == 1024 && pro_bf16.sm_rate == 1.0);
    REQUIRE(stock.sm_max_ops_per_sm_cycle == pro_bf16.peak_ops_per_sm_cycle);
    REQUIRE(stock.peak_ops_per_sm_cycle == 512 && stock.sm_rate == 0.5);
    REQUIRE(near(stock.theoretical.mean(), 243.712));
    REQUIRE(synthetic(d, "TF32", 64).sm_max_ops_per_sm_cycle == 512);
    REQUIRE(synthetic(d, "FP8.E5M2", 256).sm_max_ops_per_sm_cycle == 2048);
    REQUIRE(synthetic(d, "FP16", 128, "FP16").sm_rate == 1);
    REQUIRE(synthetic(device(120), "BF16", 128).sm_rate == 0);
    d.issue_rates = {0, 3};
    auto bf16 = synthetic(d, "BF16", 128);
    REQUIRE(bf16.sm_rate == 0.5 && bf16.peak_ops_per_sm_cycle == 512);
    REQUIRE(near(bf16.theoretical.mean(), 243.712));
    REQUIRE(synthetic(d, "FP8.E4M3", 256).peak_ops_per_sm_cycle == 1024);
    REQUIRE(synthetic(d, "FP16", 128, "FP16").peak_ops_per_sm_cycle == 1024);
    REQUIRE(synthetic(d, "BF16", 4, "BF16", "BF16").sm_rate == 0);
    REQUIRE(synthetic(d, "INT8", 256, "INT32").sm_rate == 0);
    REQUIRE(synthetic(d, "NVFP4", 512).peak_ops_per_sm_cycle == 4096);
    REQUIRE(synthetic(d, "FP4.E2M1", 256).theoretical.samples.empty());
    Report r;
    r.device = d;
    r.options.details = true;
    r.compute = {bf16, synthetic(d, "FP16", 128, "FP16")};
    std::ostringstream plain, color, json;
    print_table(plain, r, false);
    print_table(color, r, true);
    print_json(json, r);
    for (auto s : {"Fuse value", "FMLA32=3", "Rate limited", "TRUE 1/2~", "243.71", "2467 MHz",
                   "SM_RATE = 512 / 1024 = 0.5", "SM_RATE = 1024 / 1024 = 1.0", "FALSE 1/1"})
        REQUIRE(plain.str().find(s) != std::string::npos);
    REQUIRE(plain.str().find('\033') == std::string::npos);
    REQUIRE(color.str().find("\033[1;31m      TRUE 1/2~\033[0m") != std::string::npos);
    for (auto s : {"\"fmla32\":3", "\"rate_limited\":true", "\"sm_rate\":0.5", "\"rate_divisor\":2", "\"sm_reference_khz\":2467000",
                   "\"sm_max_ops_per_sm_cycle\":1024", "\"peak_ops_per_sm_cycle\":512"})
        REQUIRE(json.str().find(s) != std::string::npos);
    REQUIRE(json.str().find("\"rate_limited\":false") != std::string::npos);
    d.issue_rates.fmla32 = 7;
    REQUIRE(synthetic(d, "BF16", 128).sm_rate == 0.5);
    ref.issue_rates.fmla32 = 7;
    REQUIRE(synthetic(ref, "BF16", 128).sm_rate == 1);
    d.issue_rates.fmla32 = 0;
    d.sm_reference_khz = 2467123;
    REQUIRE(near(synthetic(d, "BF16", 128).theoretical.mean(), 170.0 * 1024 * 2800 / 1e6));
}

void test_cross_check() {
    auto tensor = [](const char* input, const char* acc, double speed) {
        Compute c;
        c.unit = "tensor";
        c.input = input;
        c.accumulator = acc;
        c.throughput.samples = {speed, speed, speed * 10}; // outlier must not set the scale
        return c;
    };
    Report r;
    r.device = device(120, "NVIDIA GeForce RTX 5090");
    r.compute = {
        tensor("FP16", "FP16", 480), tensor("TF32", "FP32", 120),
        tensor("FP8.E4M3", "FP16", 960), tensor("MXFP4", "FP32", 1920),
        tensor("FP4.E2M1", "FP32", 480), tensor("MXFP6.E3M2", "FP32", 240),
        tensor("MXFP8.E5M2", "FP32", 670), tensor("INT8", "INT32", 930),
        tensor("NVFP4", "FP32", 50000), tensor("BF16", "FP32", 90000)
    };
    auto& rows = r.compute;
    rows[8].status = "unsupported";
    rows[9].status = "error";
    cross_check_rates(r);
    REQUIRE(rows[0].sm_rate == 1 && rows[0].rate_check.anchor == "FP16->FP16");
    REQUIRE(rows[1].sm_rate == 0.5 && near(rows[1].rate_check.expected, 240));
    REQUIRE(rows[2].sm_rate == 1 && near(rows[2].rate_check.expected, 960));
    REQUIRE(rows[3].sm_rate == 1 && near(rows[3].rate_check.expected, 1920));
    REQUIRE(rows[4].sm_rate == 0.5 && near(rows[4].rate_check.expected, 960));
    REQUIRE(rows[4].theoretical.samples.empty() && !rows[4].efficiency_pct);
    REQUIRE(rows[5].sm_rate == 0.25 && rows[5].rate_check.status == "inferred");
    REQUIRE(rows[6].sm_rate == 0 && rows[6].rate_check.status == "inconclusive");
    REQUIRE(rows[7].sm_rate == 1 && !rows[7].rate_check.per_cycle);
    REQUIRE(rows[8].rate_check.status.empty() && rows[9].rate_check.status.empty());
    r.options.details = true;
    std::ostringstream out, json;
    print_table(out, r, false);
    print_json(json, r);
    for (auto s : {"Observed", "TRUE 1/2^", "FALSE 1/1^", "TRUE 1/4^", "120.00 / 240.00"})
        REQUIRE(out.str().find(s) != std::string::npos);
    REQUIRE(json.str().find("\"estimated_full_throughput\":1920") != std::string::npos);
    REQUIRE(json.str().find("\"inferred_sm_rate\":0.25") != std::string::npos);

    // The fastest normalized row may be the last one. Different clocks
    // change raw throughput, but not the per-cycle comparison.
    r.device.issue_rates = {0, 3};
    rows = {synthetic(r.device, "BF16", 128), synthetic(r.device, "FP16", 128, "FP16"),
            tensor("NVFP4", "FP32", 1920), synthetic(r.device, "INT8", 2, "INT8", "Narrow8"),
            synthetic(r.device, "FP32", 2, "FP32", "F32")};
    rows[0].throughput.samples = {240, 240, 240};
    rows[0].ops_per_sm_cycle.samples = {500, 500, 500};
    rows[1].throughput.samples = {240, 240, 240};
    rows[1].ops_per_sm_cycle.samples = {990, 990, 990};
    rows[2].ops_per_sm_cycle.samples = {4000, 4000, 4000};
    auto theory = rows[0].theoretical.samples;
    const double eff = rows[0].efficiency_pct;
    cross_check_rates(r);
    REQUIRE(rows[0].rate_check.per_cycle && rows[0].rate_check.anchor == "NVFP4->FP32");
    REQUIRE(rows[0].rate_check.status == "match" && near(rows[0].rate_check.ratio, 0.5));
    REQUIRE(rows[1].rate_check.status == "match" && near(rows[1].rate_check.ratio, 0.99));
    REQUIRE(!rows[3].sm_rate && !rows[4].sm_rate); // emulation, single Vector row
    rows[0].ops_per_sm_cycle.samples = {975, 975, 975};
    cross_check_rates(r);
    REQUIRE(rows[0].rate_check.status == "conflict" && rows[0].rate_check.inferred == 1);
    REQUIRE(rows[0].sm_rate == 0.5 && rows[0].rate_source == "same-SM table");
    REQUIRE(rows[0].theoretical.samples == theory && rows[0].efficiency_pct == eff);
    REQUIRE(rows[2].rate_check.status == "inferred");
    std::ostringstream mismatch;
    print_table(mismatch, r, false);
    REQUIRE(mismatch.str().find("0.975x!") != std::string::npos);
}

void test_memory() {
    REQUIRE(pcie_generation("2.5 GT/s PCIe") == 1);
    REQUIRE(pcie_generation("32.0 GT/s PCIe") == 5);
    REQUIRE(pcie_generation("Unknown") < 0);
    auto d = device(89, "RTX 5000 Ada");
    d.pcie_gen = pcie_generation("16.0 GT/s PCIe");
    d.pcie_width = 8;
    d.pcie_max_width = 16;
    d.memory_bus_bits = 256;
    d.memory_clock_mhz = 9000;
    d.l2_bytes = 64 << 20;
    bandwidth_limits(d);
    REQUIRE(near(d.memory_data_rate_gbps, 18));
    REQUIRE(near(d.memory_bandwidth_gb_s, 576));
    REQUIRE(near(d.pcie_bandwidth_gb_s, 16 * 128.0 / 130));
    Memory v;
    v.id = "device";
    v.bytes = 192 << 20;
    v.bandwidth_clock_mhz = 9000;
    v.read.add(685.05);
    memory_rates(d, v);
    REQUIRE(near(v.peak_gb_s, 576) && v.efficiency(v.read) > 100);
    Memory copy;
    copy.id = "d2d";
    copy.bytes = v.bytes;
    copy.bandwidth_clock_mhz = 9000;
    memory_rates(d, copy);
    REQUIRE(near(copy.peak_gb_s, 288));
    Memory small;
    small.id = "device";
    small.bytes = 16 << 20;
    small.bandwidth_clock_mhz = 9000;
    memory_rates(d, small);
    REQUIRE(small.peak_gb_s == 0);
    Memory link;
    link.id = "h2d_pinned";
    link.copy.add(13.47);
    memory_rates(d, link);
    REQUIRE(near(link.efficiency(link.copy), 85.5029296875));
    Memory mapped;
    mapped.id = "mapped";
    d.c2c = true;
    memory_rates(d, mapped);
    REQUIRE(mapped.peak_gb_s == 0);
}
} // namespace

int main() {
    test_rates();
    test_architectures();
    test_issue_rates();
    test_cross_check();
    test_memory();
    std::cout << "Rate model tests passed\n";
}
