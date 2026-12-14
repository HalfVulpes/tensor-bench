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
    for (auto sm : {50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 103, 107, 110, 120, 121}) {
        auto d = device(sm);
        auto fp32 = synthetic(d, "FP32", 2, "FP32", "F32");
        REQUIRE(!d.architecture.empty() && d.cuda_cores > 0);
        REQUIRE(fp32.peak_ops_per_sm_cycle * d.multiprocessors == d.cuda_cores * 2);
    }
    REQUIRE(device(50).tensor_cores == 0 && device(50).tensor_profile == "none");
    REQUIRE(synthetic(device(53), "FP16", 4, "FP16", "F16").peak_ops_per_sm_cycle == 512);
    REQUIRE(device(60).tensor_cores == 0);
    auto p600 = device(61, "Quadro P600");
    REQUIRE(p600.tensor_cores == 0 && p600.tensor_profile == "none");
    REQUIRE(synthetic(p600, "FP16", 4, "FP16", "F16").peak_ops_per_sm_cycle == 4);
    REQUIRE(synthetic(device(62), "FP16", 4, "FP16", "F16").peak_ops_per_sm_cycle == 512);
    auto v100 = device(70, "Tesla V100-SXM2-16GB");
    REQUIRE(v100.tensor_profile == "datacenter");
    REQUIRE(synthetic(v100, "FP16", 64, "FP32").peak_ops_per_sm_cycle == 1024);
    REQUIRE(synthetic(v100, "FP16", 64, "FP16").peak_ops_per_sm_cycle == 1024);
    REQUIRE(synthetic(device(72), "INT8", 256, "INT32").peak_ops_per_sm_cycle == 2048);
    REQUIRE(synthetic(device(75, "Tesla T4"), "BF16", 128).theoretical.samples.empty());
    REQUIRE(synthetic(device(75, "GeForce GTX 1660"), "FP16", 128).theoretical.samples.empty());
    auto t2000 = device(75, "NVIDIA T2000");
    REQUIRE(t2000.tensor_cores == 0 && t2000.tensor_profile == "none");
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

void test_rm_replies() {
    REQUIRE(!has_tensor_rate_selector(74));
    for (int sm : {75, 80, 86, 87, 89, 90, 100, 103, 110, 120, 121, 130})
        REQUIRE(has_tensor_rate_selector(sm));

    IssueRates legacy;
    const rm::SelectorsV1 v1{{}, 0, 1, 2, 3, 4, 7, 5, 6, 1};
    rm::backfill_selectors(legacy, v1);
    REQUIRE(legacy.imla0 == 0 && legacy.fmla16 == 1 && legacy.dp == 2 && legacy.fmla32 == 3);
    REQUIRE(legacy.ffma == 4 && legacy.imla1 == 7 && legacy.imla2 == 5 && legacy.imla3 == 6);
    REQUIRE(legacy.imla4 == 1 && legacy.fp16 < 0 && !legacy.throttle_mask && !legacy.throttle_credit);

    Report report;
    auto& f = report.device.issue_rates;
    rm::SelectorsV2 v2{16, {{14, 6}, {13, 5}, {12, 4}, {11, 3}, {10, 2}, {9, 1},
                            {8, 0}, {7, 7}, {6, 6}, {5, 5}, {4, 4}, {3, 3}, {2, 2},
                            {1, 1}, {0, 0}, {255, 1}}};
    rm::parse_selectors(f, v2);
    rm::backfill_selectors(f, v1);
    REQUIRE(f.fmla16 == 0 && f.dp == 1 && f.fmla32 == 2 && f.ffma == 3);
    REQUIRE(f.imla0 == 4 && f.imla1 == 5 && f.imla2 == 6 && f.imla3 == 7 && f.imla4 == 0);
    REQUIRE(f.fp16 == 1 && f.fp32 == 2 && f.dfma == 3 && f.dmla == 4 && f.ctrl0 == 5 && f.ctrl1 == 6);
    rm::parse_throttle(f, {3, {{1, 0xffffffffu}, {7, 42}, {0, 0}}});
    REQUIRE(f.throttle_mask == 0 && f.throttle_credit == 0xffffffffu);
    std::ostringstream json, plain;
    print_json(json, report);
    print_table(plain, report, false);
    for (auto s : {"\"fp16\":1", "\"fp32\":2", "\"dfma\":3", "\"dmla\":4", "\"ctrl0\":5",
                   "\"ctrl1\":6", "\"throttle_ctrl\":{\"mask\":0,\"credit\":4294967295}"})
        REQUIRE(json.str().find(s) != std::string::npos);
    for (auto s : {"FP16=1", "FP32=2", "DFMA=3", "DMLA=4", "CTRL0=5", "CTRL1=6", "CREDIT=0xffffffff"})
        REQUIRE(plain.str().find(s) != std::string::npos);

    f = {};
    v2.count = 256;
    rm::parse_selectors(f, v2);
    rm::parse_throttle(f, v2);
    REQUIRE(f.fmla16 < 0 && f.ctrl1 < 0 && !f.throttle_mask && !f.throttle_credit);
    rm::parse_selectors(f, {3, {{1, 8}, {2, 0}, {4, 0xffffffffu}}});
    REQUIRE(f.dp < 0 && f.imla0 < 0);
    rm::backfill_selectors(f, {{}, 255, 1, 0, 2, 3, 4, 5, 6, 7});
    REQUIRE(f.imla0 < 0 && f.dp == 0 && f.fmla32 == 0 && f.imla4 == 7);
    std::ostringstream missing_json, missing_plain;
    print_json(missing_json, report);
    print_table(missing_plain, report, false);
    REQUIRE(missing_json.str().find("\"throttle_ctrl\":null") != std::string::npos);
    REQUIRE(missing_json.str().find("\"imla0\":null") != std::string::npos);
    REQUIRE(missing_plain.str().find("Throttle") == std::string::npos);

    Report pre_turing;
    pre_turing.device = device(61, "Quadro P600");
    std::ostringstream pre_plain;
    print_table(pre_plain, pre_turing, false);
    REQUIRE(pre_plain.str().find("n/a (SM < 75)") != std::string::npos);
    REQUIRE(pre_plain.str().find("FMLA16=?") == std::string::npos);
}

void require_rate(const Compute& row, int maximum, int divisor, const char* source) {
    REQUIRE(row.sm_max_ops_per_sm_cycle == maximum);
    REQUIRE(row.peak_ops_per_sm_cycle == maximum / divisor);
    REQUIRE(row.sm_rate == 1.0 / divisor && row.rate_limited() == (divisor > 1));
    REQUIRE(row.rate_source == source);
}

void test_datacenter_rates() {
    for (int sm : {80, 90, 100}) {
        auto d = device(sm);
        const int half = sm == 80 ? 2048 : sm == 90 ? 4096 : 8192;
        const int fp64 = sm == 90 ? 256 : 128;
        require_rate(synthetic(d, "BF16", 128), half, 1, "same-SM table");
        auto& f = d.issue_rates;
        f.fmla16 = f.fmla32 = f.dp = f.ffma = f.imla0 = f.imla4 = 0;
        require_rate(synthetic(d, "FP16", 128, "FP16"), half, 1, "RM FMLA16");
        require_rate(synthetic(d, "BF16", 128), half, 1, "RM FMLA32");
        require_rate(synthetic(d, "TF32", 64), half / 2, 1, "RM IMLA4");
        require_rate(synthetic(d, "INT8", 256, "INT32"), half * 2, 1, "RM IMLA0");
        require_rate(synthetic(d, "FP64", 16, "FP64"), fp64, 1, "RM DP");
        require_rate(synthetic(d, "FP32", 2, "FP32", "F32"), sm == 80 ? 128 : 256, 1, "RM FFMA");
        f.dp = 1;
        f.dmla = f.dfma = 0;
        require_rate(synthetic(d, "FP64", 16, "FP64"), fp64, 2, "RM DP");
        f.fmla32 = 3;
        require_rate(synthetic(d, "BF16", 128), half, 8, "RM FMLA32");
    }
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

    auto ada = device(89, "NVIDIA GeForce RTX 4090");
    auto& f = ada.issue_rates;
    f.fmla16 = f.dp = f.ffma = f.imla0 = 0;
    f.fmla32 = f.imla2 = f.imla4 = 1;
    require_rate(synthetic(ada, "BF16", 128), 1024, 2, "RM FMLA32");
    require_rate(synthetic(ada, "TF32", 64), 512, 2, "RM IMLA4");
    require_rate(synthetic(ada, "FP8.E4M3", 256), 2048, 2, "RM IMLA2");
    require_rate(synthetic(ada, "FP8.E5M2", 256, "FP16"), 2048, 1, "RM IMLA0");
    f.fmla32 = f.imla2 = f.imla4 = 0;
    require_rate(synthetic(ada, "FP16", 128), 1024, 1, "RM FMLA32");
    require_rate(synthetic(ada, "TF32", 64), 512, 1, "RM IMLA4");
    require_rate(synthetic(ada, "FP8.E5M2", 256), 2048, 1, "RM IMLA2");

    // Independently modified channels must win over the accumulator defaults.
    f.imla0 = 1;
    f.imla2 = 3;
    f.imla4 = 5;
    f.ffma = 2;
    require_rate(synthetic(ada, "INT8", 256, "INT32"), 2048, 2, "RM IMLA0");
    require_rate(synthetic(ada, "INT4", 512, "INT32"), 4096, 2, "RM IMLA0");
    require_rate(synthetic(ada, "FP8.E4M3", 256, "FP16"), 2048, 2, "RM IMLA0");
    require_rate(synthetic(ada, "FP8.E5M2", 256), 2048, 8, "RM IMLA2");
    require_rate(synthetic(ada, "TF32", 64), 512, 32, "RM IMLA4");
    require_rate(synthetic(ada, "FP32", 2, "FP32", "F32"), 256, 4, "RM FFMA");
    REQUIRE(synthetic(ada, "INT8", 8, "INT32", "I8Dot").peak_ops_per_sm_cycle == 512);
    f.imla0 = f.imla2 = f.imla4 = -1;
    f.fmla16 = 2;
    f.fmla32 = 1;
    require_rate(synthetic(ada, "FP8.E4M3", 256, "FP16"), 2048, 4, "RM FMLA16");
    require_rate(synthetic(ada, "FP8.E5M2", 256), 2048, 2, "RM FMLA32");
    require_rate(synthetic(ada, "TF32", 64), 512, 2, "RM FMLA32");
}

void test_blackwell_rates() {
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
    require_rate(synthetic(d, "FP4.E2M1", 256), 2048, 2, "same-SM table");

    // GB202 V2 omits DP. The 5090 returns a zero throttle mask, no credit.
    rm::parse_selectors(d.issue_rates, {8, {{0, 0}, {2, 3}, {3, 0}, {4, 0},
                                            {5, 3}, {6, 3}, {7, 0}, {8, 3}}});
    REQUIRE(d.issue_rates.dp < 0);
    rm::backfill_selectors(d.issue_rates, {{}, 0, 0, 0, 3, 0, 3, 3, 0, 3});
    rm::parse_throttle(d.issue_rates, {1, {{0, 0}}});
    rm::parse_selectors(ref.issue_rates, {10, {{0, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0},
                                              {6, 0}, {7, 0}, {8, 0}, {9, 0}, {10, 0}}});
    rm::backfill_selectors(ref.issue_rates, {});
    REQUIRE(near(synthetic(d, "BF16", 128).theoretical.mean(), 243.712));
    REQUIRE(synthetic(d, "BF16", 4, "BF16", "BF16").sm_rate == 0);
    REQUIRE(synthetic(d, "FP64", 16, "FP64").theoretical.samples.empty());

    struct Path {
        const char *input, *acc;
        int ops, maximum, divisor;
        const char* source;
    };
    const Path paths[] = {
        {"FP16", "FP16", 128, 1024, 1, "RM FMLA16"},
        {"FP16", "FP32", 128, 1024, 2, "RM FMLA32"},
        {"BF16", "FP32", 128, 1024, 2, "RM FMLA32"},
        {"TF32", "FP32", 64, 512, 2, "RM IMLA4"},
        {"INT8", "INT32", 256, 2048, 1, "RM IMLA0"},
        {"FP8.E4M3", "FP16", 256, 2048, 1, "RM IMLA0"},
        {"FP8.E5M2", "FP16", 256, 2048, 1, "RM IMLA0"},
        {"FP8.E4M3", "FP32", 256, 2048, 2, "RM IMLA2"},
        {"FP8.E5M2", "FP32", 256, 2048, 2, "RM IMLA2"},
        {"FP6.E3M2", "FP16", 256, 2048, 2, "RM IMLA1"},
        {"FP6.E3M2", "FP32", 256, 2048, 2, "RM IMLA1"},
        {"FP6.E2M3", "FP16", 256, 2048, 2, "RM IMLA1"},
        {"FP6.E2M3", "FP32", 256, 2048, 2, "RM IMLA1"},
        {"FP4.E2M1", "FP16", 256, 2048, 2, "RM IMLA1"},
        {"FP4.E2M1", "FP32", 256, 2048, 2, "RM IMLA1"},
        {"MXFP6.E3M2", "FP32", 256, 2048, 2, "RM IMLA1"},
        {"MXFP6.E2M3", "FP32", 256, 2048, 2, "RM IMLA1"},
        {"MXFP8.E4M3", "FP32", 256, 2048, 1, "same-SM table"},
        {"MXFP8.E5M2", "FP32", 256, 2048, 1, "same-SM table"},
        {"MXFP4", "FP32", 512, 4096, 1, "same-SM table"},
        {"NVFP4", "FP32", 512, 4096, 1, "same-SM table"}
    };
    Report r;
    r.device = d;
    r.options.details = true;
    auto gb10 = device(121);
    gb10.issue_rates = d.issue_rates;
    for (const auto& p : paths) {
        auto row = synthetic(d, p.input, p.ops, p.acc);
        require_rate(row, p.maximum, p.divisor, p.source);
        require_rate(synthetic(ref, p.input, p.ops, p.acc), p.maximum, 1, p.source);
        require_rate(synthetic(gb10, p.input, p.ops, p.acc), p.maximum, p.divisor, p.source);
        row.ops_per_sm_cycle.samples.assign(3, 0.98 * p.maximum / p.divisor);
        r.compute.push_back(row);
    }
    auto fp32 = synthetic(d, "FP32", 2, "FP32", "F32");
    auto fp64 = synthetic(d, "FP64", 2, "FP64", "F64");
    require_rate(fp32, 256, 1, "RM FFMA");
    REQUIRE(fp64.peak_ops_per_sm_cycle == 4 && fp64.rate_source.empty());
    fp32.ops_per_sm_cycle.samples.assign(3, 256);
    fp64.ops_per_sm_cycle.samples.assign(3, 4);
    r.compute.push_back(fp32);
    r.compute.push_back(fp64);
    cross_check_rates(r);
    for (const auto& row : r.compute) {
        if (row.kernel == "F64") {
            REQUIRE(row.rate_check.scale == 1.0 / 64 && row.sm_rate == 1 && !row.rate_limited());
        } else REQUIRE(row.rate_check.status == "match");
    }
    std::ostringstream plain, color, json;
    print_table(plain, r, false);
    print_table(color, r, true);
    print_json(json, r);
    for (auto s : {"Fuse value", "FMLA16=0", "FMLA32=3", "DP=0", "FFMA=0", "IMLA0=0", "IMLA1=3",
                   "IMLA2=3", "IMLA3=0", "IMLA4=3", "Throttle", "MASK=0x0", "Rate limited",
                   "TRUE 1/2 (RM FMLA32)", "TRUE 1/2 (RM IMLA1)", "243.71", "2467 MHz",
                   "SM_RATE = 512 / 1024 = 0.5", "SM_RATE = 1024 / 1024 = 1.0", "FALSE 1/1"})
        REQUIRE(plain.str().find(s) != std::string::npos);
    for (auto s : {"TRUE 1/2~", "TRUE 1/2^", "x!", "CREDIT="}) REQUIRE(plain.str().find(s) == std::string::npos);
    REQUIRE(plain.str().find('\033') == std::string::npos);
    REQUIRE(color.str().find("\033[1;31m       TRUE 1/2\033[0m") != std::string::npos);
    for (auto s : {"\"fmla16\":0", "\"fmla32\":3", "\"dp\":0", "\"ffma\":0", "\"imla0\":0",
                   "\"imla1\":3", "\"imla2\":3", "\"imla3\":0", "\"imla4\":3", "\"fp16\":null",
                   "\"throttle_ctrl\":{\"mask\":0,\"credit\":null}", "\"rate_source\":\"RM IMLA1\"",
                   "\"rate_limited\":true", "\"sm_rate\":0.5", "\"rate_divisor\":2", "\"sm_reference_khz\":2467000",
                   "\"sm_max_ops_per_sm_cycle\":1024", "\"peak_ops_per_sm_cycle\":512"})
        REQUIRE(json.str().find(s) != std::string::npos);
    REQUIRE(json.str().find("\"rate_limited\":false") != std::string::npos);

    d.issue_rates.imla1 = 0;
    require_rate(synthetic(d, "FP6.E3M2", 256), 2048, 1, "RM IMLA1");
    require_rate(synthetic(d, "FP8.E4M3", 256), 2048, 2, "RM IMLA2");
    d.issue_rates.imla1 = -1;
    require_rate(synthetic(d, "MXFP6.E2M3", 256), 2048, 2, "same-SM table");
    for (int code : {1, 2, 4, 5, 6, 7}) {
        d.issue_rates.fmla32 = ref.issue_rates.fmla32 = code;
        require_rate(synthetic(d, "BF16", 128), 1024, 2, "same-SM table");
        require_rate(synthetic(ref, "BF16", 128), 1024, 1, "same-SM table");
        gb10.issue_rates.imla1 = code;
        require_rate(synthetic(gb10, "FP4.E2M1", 256), 2048, 1, "same-SM table");
    }
    // A present but unknown IMLA code must not select a known FMLA code.
    d.issue_rates.fmla32 = 0;
    d.issue_rates.imla0 = d.issue_rates.imla1 = d.issue_rates.imla2 = d.issue_rates.imla4 = 7;
    require_rate(synthetic(d, "TF32", 64), 512, 2, "same-SM table");
    require_rate(synthetic(d, "FP8.E4M3", 256), 2048, 2, "same-SM table");
    require_rate(synthetic(d, "FP8.E5M2", 256, "FP16"), 2048, 1, "same-SM table");
    require_rate(synthetic(d, "MXFP6.E3M2", 256), 2048, 2, "same-SM table");
    r.device = d;
    r.compute = {synthetic(d, "TF32", 64)};
    std::ostringstream fallback;
    print_table(fallback, r, false);
    REQUIRE(fallback.str().find("TRUE 1/2~") != std::string::npos);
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
    REQUIRE(rows[0].sm_rate == 0.5 && rows[0].rate_source == "RM FMLA32");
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
    test_rm_replies();
    test_datacenter_rates();
    test_issue_rates();
    test_blackwell_rates();
    test_cross_check();
    test_memory();
    std::cout << "Rate model tests passed\n";
}
