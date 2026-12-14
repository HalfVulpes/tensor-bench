// SPDX-License-Identifier: Apache-2.0
#include "bench.hpp"
#include <array>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <utility>

namespace tb {
namespace {
// Small write-only JSON formatter. Keep all escaping and number formatting here.
struct Json {
    std::string text;
    Json() : text("null") {}
    Json(const std::string& s) : text("\"") {
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char c : s) {
            if (c == '"' || c == '\\') text += '\\';
            if (c < 32) {
                text += "\\u00";
                text += hex[c >> 4];
                text += hex[c & 15];
            } else text += char(c);
        }
        text += '"';
    }
    Json(const char* s) : Json(std::string(s)) {}
    Json(bool b) : text(b ? "true" : "false") {}
    Json(int n) : text(std::to_string(n)) {}
    Json(uint64_t n) : text(std::to_string(n)) {}
    Json(double n) {
        std::ostringstream out;
        out << std::setprecision(15) << n;
        text = out.str();
    }
};
Json object(std::initializer_list<std::pair<const char*, Json>> fields) {
    Json result;
    result.text = "{";
    for (const auto& [key, value] : fields) {
        if (result.text.size() > 1) result.text += ',';
        result.text += Json(key).text + ":" + value.text;
    }
    result.text += '}';
    return result;
}
template<class T, class Convert>
Json array(const std::vector<T>& entries, Convert convert) {
    Json result;
    result.text = "[";
    for (const auto& entry : entries) {
        if (result.text.size() > 1) result.text += ',';
        result.text += Json(convert(entry)).text;
    }
    result.text += ']';
    return result;
}
Json optional_int(int n) { return n < 0 ? Json() : Json(n); }
Json positive(double n) { return n > 0 && std::isfinite(n) ? Json(n) : Json(); }
Json known(const std::string& s) { return s.empty() ? Json() : Json(s); }
Json clocks(const Clocks& c) {
    return object({{"sm_mhz", optional_int(c.sm_mhz)}, {"memory_mhz", optional_int(c.memory_mhz)}});
}
Json fuse_values(const IssueRates& r) {
    return object({{"fmla16", optional_int(r.fmla16)}, {"fmla32", optional_int(r.fmla32)},
        {"dp", optional_int(r.dp)}, {"ffma", optional_int(r.ffma)}, {"imla0", optional_int(r.imla0)},
        {"imla1", optional_int(r.imla1)}, {"imla2", optional_int(r.imla2)}, {"imla3", optional_int(r.imla3)},
        {"imla4", optional_int(r.imla4)}, {"fp16", optional_int(r.fp16)}, {"fp32", optional_int(r.fp32)},
        {"dfma", optional_int(r.dfma)}, {"dmla", optional_int(r.dmla)},
        {"ctrl0", optional_int(r.ctrl0)}, {"ctrl1", optional_int(r.ctrl1)}});
}
Json throttle_ctrl(const IssueRates& r) {
    if (!r.throttle_mask && !r.throttle_credit) return {};
    return object({{"mask", r.throttle_mask ? Json(uint64_t(*r.throttle_mask)) : Json()},
                   {"credit", r.throttle_credit ? Json(uint64_t(*r.throttle_credit)) : Json()}});
}
Json stats(const Stats& s) {
    if (s.samples.empty()) return {};
    auto bounds = std::minmax_element(s.samples.begin(), s.samples.end());
    return object({{"mean", s.mean()}, {"median", s.median()}, {"min", *bounds.first}, {"max", *bounds.second},
                   {"samples", array(s.samples, [](double v) { return v; })}});
}
double timed_compute_seconds(const Report& r) {
    double ms = 0;
    for (const auto& c : r.compute)
        ms = std::accumulate(c.elapsed_ms.samples.begin(), c.elapsed_ms.samples.end(), ms);
    return ms / 1000;
}
Json compute_row(const Compute& c) {
    const auto& check = c.rate_check;
    auto comparison = check.status.empty() ? Json() : object({
        {"basis", check.per_cycle ? "ops_per_sm_cycle" : "throughput"},
        {"anchor", check.anchor}, {"scale", check.scale}, {"estimated_full_throughput", check.expected},
        {"observed_ratio", check.ratio}, {"inferred_sm_rate", positive(check.inferred)}, {"status", check.status}});
    auto instructions = object({{"scope", "inner-loop PTX per warp"},
        {"instructions_per_sample", c.warp_instructions ? Json(c.warp_instructions) : Json()},
        {"instructions_per_step", c.warp_instructions ? Json(c.instructions_per_step) : Json()},
        {"ops_per_instruction", positive(c.ops_per_instruction)}, {"ginst_s", stats(c.ginst_s)},
        {"instructions_per_sm_cycle", stats(c.inst_per_sm_cycle)},
        {"ops_per_sm_cycle", stats(c.ops_per_sm_cycle)}});
    return object({{"unit", c.unit}, {"input", c.input}, {"accumulator", c.accumulator},
        {"kernel", c.kernel}, {"image_sm", c.image},
        {"build_sass", c.build_sass.empty() ? Json() : Json(c.build_sass)},
        {"library", c.library}, {"instruction", c.instruction}, {"implementation", c.implementation},
        {"status", c.status}, {"reason", c.reason}, {"metric", c.metric()},
        {"throughput", stats(c.throughput)}, {"elapsed_ms", stats(c.elapsed_ms)},
        {"kernel_elapsed_ms", stats(c.kernel_ms)},
        {"sample_count", uint64_t(c.elapsed_ms.samples.size())},
        {"clock_delta_mhz", c.clock_delta_mhz ? Json(*c.clock_delta_mhz) : Json()},
        {"clock_delta_pct", c.clock_delta_pct ? Json(*c.clock_delta_pct) : Json()},
        {"sm_clock_mhz", stats(c.sm_clock_mhz)}, {"theoretical_throughput", stats(c.theoretical)},
        {"peak_ops_per_sm_cycle", positive(c.peak_ops_per_sm_cycle)}, {"peak_basis", known(c.peak_basis)},
        {"sm_max_ops_per_sm_cycle", positive(c.sm_max_ops_per_sm_cycle)},
        {"sm_rate", positive(c.sm_rate)}, {"rate_limited", c.sm_rate > 0 ? Json(c.rate_limited()) : Json()},
        {"rate_divisor", c.sm_rate > 0 ? Json(1.0 / c.sm_rate) : Json()}, {"rate_source", known(c.rate_source)},
        {"rate_check", comparison},
        {"efficiency_pct", positive(c.efficiency_pct)}, {"instruction_throughput", instructions},
        {"operations_per_sample", c.operations}, {"blocks", c.blocks}, {"threads_per_block", c.threads},
        {"clock_snapshot_after", clocks(c.clocks)}, {"timer", "globaltimer_block_envelope"},
        {"unroll", c.unroll}, {"ops_per_thread_step", c.ops_per_thread_step},
        {"iterations", c.iterations}, {"independent_chains", c.chains}});
}
Json memory_row(const Memory& m) {
    return object({{"id", m.id}, {"path", m.path}, {"allocation", m.allocation}, {"engine", m.engine},
        {"theoretical_GB_s", positive(m.peak_gb_s)}, {"peak_basis", known(m.peak_basis)},
        {"bandwidth_clock_mhz", optional_int(m.bandwidth_clock_mhz)},
        {"read_efficiency_pct", positive(m.efficiency(m.read))},
        {"write_efficiency_pct", positive(m.efficiency(m.write))},
        {"copy_efficiency_pct", positive(m.efficiency(m.copy))},
        {"clock_snapshot_after", clocks(m.clocks)}, {"latency_kind", m.latency_kind.empty() ? Json() : Json(m.latency_kind)},
        {"read_passes", m.read_passes}, {"working_set_bytes", m.bytes}, {"method", m.method}, {"status", m.status}, {"reason", m.reason},
        {"read_GB_s", stats(m.read)}, {"write_GB_s", stats(m.write)}, {"copy_GB_s", stats(m.copy)},
        {"latency_ns", stats(m.latency_ns)}, {"allocation_us", stats(m.allocation_us)}});
}
std::string number(double x) {
    if (!(x > 0)) return "-";
    std::ostringstream out;
    out << std::fixed << std::setprecision(x < 0.1 ? 4 : x < 10 ? 3 : x < 1000 ? 2 : 1) << x;
    return out.str();
}
std::string number(const Stats& s) { return s.samples.empty() ? "-" : number(s.median()); }
std::string average(const Stats& s) { return s.samples.empty() ? "-" : number(s.mean()); }
std::string bytes(uint64_t size) {
    if (!size) return "-";
    std::ostringstream out;
    if (size < (1 << 20)) out << size / 1024 << " KiB";
    else if (size >= (1ull << 30)) out << std::setprecision(4) << size / 1073741824.0 << " GiB";
    else out << std::setprecision(4) << size / 1048576.0 << " MiB";
    return out.str();
}
std::string version(int v) {
    return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10);
}
} // namespace

void print_error(std::ostream& out, const std::string& message) {
    out << object({{"schema_version", 1}, {"status", "error"}, {"error", message}}).text << '\n';
}

void print_json(std::ostream& out, const Report& r) {
    const auto& d = r.device;
    const auto& n = r.numa;
    const auto& o = r.options;
    auto device = object({{"index", d.index}, {"name", d.name}, {"pci_id", d.pci_id}, {"uuid", d.uuid},
        {"architecture", known(d.architecture)}, {"tensor_profile", d.tensor_profile},
        {"sm_reference_khz", positive(d.sm_reference_khz)},
        {"sm_reference_mhz", positive(d.sm_reference_khz / 1000.0)},
        {"fuse_values", fuse_values(d.issue_rates)}, {"throttle_ctrl", throttle_ctrl(d.issue_rates)},
        {"pci_vendor_id", known(d.pci_vendor_id)}, {"pci_device_id", known(d.pci_device_id)},
        {"pci_subsystem_vendor_id", known(d.pci_subsystem_vendor_id)},
        {"pci_subsystem_id", known(d.pci_subsystem_id)}, {"cuda_cores", optional_int(d.cuda_cores)},
        {"tensor_cores", optional_int(d.tensor_cores)}, {"core_count_basis", "visible SM count x cores per SM"},
        {"nvml_cuda_cores", optional_int(d.nvml_cuda_cores)}, {"memory_bus_width_bits", optional_int(d.memory_bus_bits)},
        {"memory_clock_mhz", optional_int(d.memory_clock_mhz)}, {"memory_clock_source", known(d.memory_clock_source)},
        {"memory_max_clock_mhz", optional_int(d.memory_max_mhz)}, {"memory_data_rate_gbps", positive(d.memory_data_rate_gbps)},
        {"memory_theoretical_GB_s", positive(d.memory_bandwidth_gb_s)}, {"integrated", d.integrated},
        {"pcie_current_gen", optional_int(d.pcie_gen)}, {"pcie_current_width", optional_int(d.pcie_width)},
        {"pcie_max_gen", optional_int(d.pcie_max_gen)}, {"pcie_max_width", optional_int(d.pcie_max_width)},
        {"pcie_one_way_GB_s", positive(d.pcie_bandwidth_gb_s)},
        {"ecc", known(d.ecc)}, {"virtualization", known(d.virtualization)}, {"vbios", known(d.vbios)},
        {"sm", d.sm}, {"multiprocessors", d.multiprocessors}, {"memory_bytes", d.memory_bytes},
        {"l2_bytes", d.l2_bytes}, {"driver", d.driver}, {"cuda_driver_api", d.driver_api},
        {"cuda_runtime", d.runtime}, {"cuda_toolkit", d.toolkit}, {"ats", d.ats},
        {"c2c_enabled", d.c2c ? Json(*d.c2c) : Json()},
        {"pcie_link_speed", d.link_speed}, {"pcie_link_width", d.link_width}});
    auto numa = object({{"mode", o.numa}, {"node", optional_int(n.node)}, {"source", n.source},
        {"cpu_bound", n.bound}, {"cpus", n.cpus}, {"memory_policy", n.memory_policy},
        {"warnings", array(n.warnings, [](const std::string& s) { return s; })}});
    auto peer = o.peer < 0 ? Json() : object({{"index", o.peer}, {"pci_id", r.peer_pci_id},
                                             {"numa_node", optional_int(r.peer_node)}});
    auto config = object({{"suite", o.suite}, {"warmup", o.warmup}, {"samples", o.samples},
                          {"compute_duration_s", o.suite == "compute" || o.suite == "all" ? o.duration_s : 0},
                          {"compute_timed_s", timed_compute_seconds(r)},
                          {"sm_clock_source", "in-kernel sum(delta clock64) / sum(delta globaltimer)"},
                          {"sm_reference_source", "cudaDevAttrClockRate"},
                          {"efficiency", "100 * mean(measured) / theoretical_at_mean_sm_clock"},
                          {"size_mib", o.size_mib}, {"operations_per_mac", 2}, {"sparsity", "dense"}});
    out << object({{"schema_version", 1}, {"version", TB_VERSION}, {"timestamp_utc", r.timestamp},
        {"host", object({{"cpu", r.cpu}, {"linux_kernel", r.os_kernel}})},
        {"status", r.failed() ? "partial" : "ok"}, {"backend", r.backend}, {"device", device},
        {"peer", peer}, {"numa", numa}, {"config", config}, {"compute", array(r.compute, compute_row)},
        {"memory", array(r.memory, memory_row)}}).text << '\n';
}

namespace {
struct Style {
    const char *title, *dim, *warn, *limited, *reset;
    explicit Style(bool color) : title(color ? "\033[1;36m" : ""), dim(color ? "\033[2m" : ""),
        warn(color ? "\033[33m" : ""), limited(color ? "\033[1;31m" : ""), reset(color ? "\033[0m" : "") {}
};
std::string val(int n) { return n > 0 ? std::to_string(n) : "?"; }
std::string label(const std::string& s) { return s.empty() ? "unknown" : s; }
std::string fixed(double value, int digits = 1) {
    if (!(value > 0)) return "-";
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << value;
    return s.str();
}
std::string fixed_mean(const Stats& s, int digits) {
    return s.samples.empty() ? "-" : fixed(s.mean(), digits);
}
std::string link(int gen, int lanes) { return "Gen" + val(gen) + " x" + val(lanes); }
std::string selector(int value) { return value < 0 ? "?" : std::to_string(value); }
std::string clock_delta(const Compute& c) {
    if (!c.clock_delta_mhz || !c.clock_delta_pct) return "-";
    std::ostringstream out;
    out << std::showpos << std::fixed << std::setprecision(0) << std::round(*c.clock_delta_mhz)
        << "MHz(" << std::setprecision(1) << *c.clock_delta_pct << "%)";
    return out.str();
}
std::string limit_label(const Compute& c) {
    if (c.implementation == "emulated") return "n/a";
    if (!c.sm_rate) return c.rate_source.empty() && c.rate_check.status.empty() ? "-" : "?";
    const std::string label = c.rate_limited() ? "TRUE " : "FALSE ";
    if (c.rate_check.status == "inferred")
        return label + "1/" + std::to_string(std::lround(1 / c.sm_rate)) + "^";
    const int current = int(c.peak_ops_per_sm_cycle);
    const int common = std::gcd(current, c.sm_max_ops_per_sm_cycle);
    const auto ratio = std::to_string(current / common) + "/" + std::to_string(c.sm_max_ops_per_sm_cycle / common);
    return label + ratio + (c.rate_source == "same-SM table" ? "~" : "");
}

void hardware(std::ostream& out, const Report& r, Style style) {
    const auto& d = r.device;
    const auto& n = r.numa;
    auto pair = [&](const char* a, const std::string& x, const char* b, const std::string& y) {
        out << std::left << std::setw(20) << a << std::setw(27) << x << std::setw(20) << b << y << '\n';
    };
    out << style.title << "tensor-bench  " TB_VERSION << style.reset << "   GPU " << d.index
        << "   " << d.name << "   " << d.pci_id << "\n\n";
    pair("GPU Architecture", label(d.architecture) + " (sm_" + val(d.sm) + ")",
         "SM Count", val(d.multiprocessors));
    pair("CUDA Cores", val(d.cuda_cores), "Tensor Cores", selector(d.tensor_cores));
    pair("SM Reference", fixed(d.sm_reference_khz / 1000.0, d.sm_reference_khz % 1000 ? 3 : 0) + " MHz",
         "Reference source", "cudaDevAttrClockRate");
    const auto& f = d.issue_rates;
    if (d.sm > 0 && d.sm < 75) {
        pair("Fuse values (RM)", "n/a (SM < 75)", "Tensor profile", d.tensor_profile);
    } else {
        pair("Fuse values (RM)", "FMLA16=" + selector(f.fmla16) + "  FMLA32=" + selector(f.fmla32),
             "Tensor profile", d.tensor_profile);
        out << std::setw(20) << "" << "DP=" << selector(f.dp) << "  FFMA=" << selector(f.ffma)
            << "  IMLA0=" << selector(f.imla0) << "  IMLA1=" << selector(f.imla1)
            << "  IMLA2=" << selector(f.imla2) << "  IMLA3=" << selector(f.imla3)
            << "  IMLA4=" << selector(f.imla4) << '\n';
        if (f.fp16 >= 0 || f.fp32 >= 0 || f.dfma >= 0 || f.dmla >= 0 || f.ctrl0 >= 0 || f.ctrl1 >= 0)
            out << std::setw(20) << "" << "FP16=" << selector(f.fp16) << "  FP32=" << selector(f.fp32)
                << "  DFMA=" << selector(f.dfma) << "  DMLA=" << selector(f.dmla)
                << "  CTRL0=" << selector(f.ctrl0) << "  CTRL1=" << selector(f.ctrl1) << '\n';
    }
    if (f.throttle_mask || f.throttle_credit) {
        out << std::setw(20) << "Throttle (RM)" << std::hex;
        if (f.throttle_mask) out << "MASK=0x" << *f.throttle_mask;
        if (f.throttle_credit) out << (f.throttle_mask ? "  " : "") << "CREDIT=0x" << *f.throttle_credit;
        out << std::dec << '\n';
    }
    pair("PCI Device ID", label(d.pci_device_id), "PCI Subsystem ID", label(d.pci_subsystem_id));
    pair("PCI Vendor ID", label(d.pci_vendor_id), "Subsystem Vendor", label(d.pci_subsystem_vendor_id));
    pair("PCIe Max", link(d.pcie_max_gen, d.pcie_max_width),
         "PCIe Current", link(d.pcie_gen, d.pcie_width));
    pair("Memory / L2", bytes(d.memory_bytes) + " / " + bytes(d.l2_bytes),
         "Memory Bus Width", val(d.memory_bus_bits) + " bit");
    pair("Memory Clock", val(d.memory_clock_mhz) + " MHz", "Memory Data Rate",
         fixed(d.memory_data_rate_gbps, 3) + " Gb/s/pin");
    pair("Memory Clock Max", val(d.memory_max_mhz) + " MHz", "Memory Bandwidth",
         fixed(d.memory_bandwidth_gb_s) + " GB/s");
    pair("ECC", label(d.ecc), "Virtualization", label(d.virtualization));
    pair("VBIOS", label(d.vbios), "Driver / CUDA", label(d.driver) + " / " + version(d.runtime));
    pair("ATS", d.ats ? "yes" : "no", "NVLink-C2C", !d.c2c ? "unknown" : *d.c2c ? "enabled" : "disabled");
    if (d.nvml_cuda_cores > 0 && d.cuda_cores > 0 && d.nvml_cuda_cores != d.cuda_cores)
        out << style.warn << "NVML reports " << d.nvml_cuda_cores
            << " CUDA cores. Rates use the SM count visible to CUDA." << style.reset << '\n';
    out << '\n' << r.cpu << "   NUMA " << (n.node >= 0 ? std::to_string(n.node) : "?")
        << " (" << n.source << ")\nCPUs " << (n.bound ? n.cpus : "unbound") << "   memory " << n.memory_policy;
    if (r.options.suite != "info") out << "   warm-up " << r.options.warmup;
    if (!r.compute.empty()) out << "   compute " << fixed(timed_compute_seconds(r), 2) << " s timed";
    if (!r.memory.empty()) out << "   memory median of " << r.options.samples;
    out << '\n';
    if (r.options.peer >= 0) out << "Peer " << r.options.peer << "   " << r.peer_pci_id
                                 << "   NUMA " << r.peer_node << '\n';
    for (const auto& w : n.warnings) out << style.warn << "Warning: " << w << style.reset << '\n';
}

void grid(std::ostream& out, const Report& r, Style style) {
    constexpr std::array<const char*, 7> acc = {"INT8", "INT16", "INT32", "FP16", "BF16", "FP32", "FP64"};
    out << std::left << std::setw(9) << "Unit" << std::setw(11) << "Input" << std::right;
    for (auto a : acc) out << std::setw(9) << a;
    out << '\n' << style.dim << std::string(83, '-') << style.reset << '\n';
    std::string unit, input;
    for (const auto& c : r.compute) {
        if (c.status == "unsupported" || (unit == c.unit && input == c.input)) continue;
        if (!unit.empty() && unit != c.unit) out << '\n';
        out << std::left << std::setw(9) << (unit == c.unit ? "" : c.unit == "tensor" ? "Tensor" : "Vector")
            << std::setw(11) << c.input << std::right;
        unit = c.unit;
        input = c.input;
        for (auto a : acc) {
            std::string value = "-";
            for (const auto& item : r.compute) {
                if (item.unit != unit || item.input != input || item.accumulator != a) continue;
                if (item.status == "unsupported") value = "n/a";
                else if (item.status == "error") value = "ERR";
                else value = average(item.throughput) + (item.implementation == "emulated" ? "*" : "");
            }
            out << (value == "-" || value == "n/a" ? style.dim : value == "ERR" ? style.warn : style.title)
                << std::setw(9) << value << style.reset;
        }
        out << '\n';
    }
}

void rates(std::ostream& out, const Report& r, Style style) {
    out << std::left << std::setw(9) << "Unit" << std::setw(12) << "Input" << std::setw(7) << "Acc"
        << std::right << std::setw(8) << "Avg MHz" << std::setw(20) << "vs Reference" << std::setw(10) << "Actual"
        << std::setw(10) << "Theory" << std::setw(9) << "Eff." << std::setw(11) << "Ginst/s"
        << std::setw(11) << "I/SM/cyc" << std::setw(15) << "Rate limited" << std::setw(11) << "Observed"
        << '\n' << style.dim << std::string(133, '-') << style.reset << '\n';
    std::string unit;
    for (const auto& c : r.compute) {
        if (c.status == "unsupported") continue;
        if (!unit.empty() && unit != c.unit) out << '\n';
        out << std::left << std::setw(9) << (unit == c.unit ? "" : c.unit == "tensor" ? "Tensor" : "Vector")
            << std::setw(12) << c.input << std::setw(7) << (c.accumulator + (c.implementation == "emulated" ? "*" : ""))
            << std::right;
        unit = c.unit;
        if (c.status == "error") {
            out << style.warn << "   ERR   " << c.reason << style.reset << '\n';
            continue;
        }
        const auto& check = c.rate_check;
        const bool conflict = check.status == "conflict";
        const auto observed = check.ratio > 0 ? fixed(check.ratio, 3) + (conflict ? "x!" : "x") : "-";
        const bool over = c.efficiency_pct > 100;
        out << std::setw(8) << fixed_mean(c.sm_clock_mhz, 0)
            << std::setw(20) << clock_delta(c)
            << style.title << std::setw(10) << average(c.throughput) << style.reset
            << std::setw(10) << average(c.theoretical)
            << (over ? style.warn : "") << std::setw(9)
            << (c.efficiency_pct > 0 ? fixed(c.efficiency_pct) + (over ? "%!" : "%") : "-") << style.reset
            << std::setw(11) << fixed_mean(c.ginst_s, 2) << std::setw(11) << fixed_mean(c.inst_per_sm_cycle, 4)
            << (c.rate_limited() ? style.limited : "") << std::setw(15) << limit_label(c) << style.reset
            << (conflict ? style.warn : "") << std::setw(11) << observed << style.reset << '\n';
    }
    out << "\nThroughput uses the in-kernel math interval. Theory uses mean in-kernel MHz.\n"
        << "Eff. uses mean Actual / Theory. %! flags a measurement above the modeled rate.\n"
        << "Rate limited uses ~ for product data, ^ for measured ratios and ? for inconclusive results.\n"
        << "Observed compares normalized speeds within each unit. ! marks disagreement.\n";
}

void compute_table(std::ostream& out, const Report& r, Style style) {
    out << '\n' << style.title << "01   COMPUTE" << style.reset
        << "   mean dense INT TOPS / FP TFLOP/s   |   CUDA inline PTX   |   2 ops/MAC\n";
    const bool audited = std::all_of(r.compute.begin(), r.compute.end(), [](const Compute& row) {
        return row.status != "ok" || !row.build_sass.empty();
    });
    out << "Build-time SASS check   " << (audited ? "register-only arithmetic loops" : "incomplete or unavailable")
        << "\n\n";
    if (r.options.matrix) grid(out, r, style);
    else rates(out, r, style);
    auto skipped = std::count_if(r.compute.begin(), r.compute.end(),
        [](const Compute& row) { return row.status == "unsupported"; });
    out << "* emulated   - unavailable   " << skipped << " skipped   --details for methods and limits\n";
    if (r.options.details) out << "\n  Input -> Acc   PTX   [build SASS]   implementation\n";
    for (const auto& c : r.compute) {
        if (!r.options.details && !(r.options.matrix && c.status == "error")) continue;
        out << "  " << c.unit << "  " << c.input << " -> " << c.accumulator << "   "
            << c.instruction << (c.build_sass.empty() ? "" : "   [" + c.build_sass + "]")
            << "   " << (c.status == "ok" ? c.implementation : c.reason) << '\n';
        if (c.status != "ok") continue;
        out << "    " << c.elapsed_ms.samples.size() << " samples   " << fixed(c.ops_per_instruction, 0) << " ops/warp inst   "
            << fixed_mean(c.ops_per_sm_cycle, 2) << " / " << fixed(c.peak_ops_per_sm_cycle, 0)
            << " ops/SM/cycle   " << c.peak_basis;
        if (!c.rate_source.empty()) out << "   " << limit_label(c) << " (" << c.rate_source << ")";
        if (c.sm_rate > 0 && c.rate_check.status != "inferred")
            out << "   SM_RATE = " << fixed(c.peak_ops_per_sm_cycle, 0) << " / " << c.sm_max_ops_per_sm_cycle
                << " = " << c.sm_rate << (c.sm_rate == 1 ? ".0" : "");
        out << '\n';
        const auto& check = c.rate_check;
        if (!check.status.empty()) {
            out << "    " << check.status << "   anchor " << check.anchor
                << (check.per_cycle ? " (per cycle)" : " (throughput)") << "   scale " << check.scale
                << "   median " << fixed(c.throughput.median(), 2) << " / " << fixed(check.expected, 2)
                << " " << c.metric() << " = " << fixed(check.ratio, 3);
            if (check.inferred) out << "   inferred SM_RATE = " << check.inferred;
            out << '\n';
        }
    }
}

void memory_table(std::ostream& out, const Report& r, Style style) {
    out << '\n' << style.title << "02   MEMORY" << style.reset
        << "   GB/s   |   dependent load or synchronized 4-byte copy\n\n"
        << std::left << std::setw(12) << "Engine" << std::setw(26) << "Path / host allocation" << std::right
        << std::setw(9) << "Set" << std::setw(9) << "Read" << std::setw(9) << "Write"
        << std::setw(9) << "Copy" << std::setw(9) << "Peak" << std::setw(13) << "Eff % R/W"
        << std::setw(10) << "Lat ns" << '\n' << style.dim << std::string(106, '-') << style.reset << '\n';
    for (const auto& m : r.memory) {
        if (m.id.rfind("alloc_", 0) == 0 || m.status == "unsupported") continue;
        bool host_copy = m.id.rfind("h2d_", 0) == 0 || m.id.rfind("d2h_", 0) == 0;
        std::string name = host_copy ? m.path + " " + m.allocation : m.path;
        out << std::left << std::setw(12) << m.engine << std::setw(26) << name << std::right
            << std::setw(9) << bytes(m.bytes);
        if (m.status == "error") {
            out << style.warn << "  ERR  " << m.reason << style.reset;
        } else {
            std::string eff = "-";
            if (m.peak_gb_s > 0) {
                if (!m.copy.samples.empty()) eff = fixed(m.efficiency(m.copy));
                else eff = fixed(m.efficiency(m.read)) + "/" + fixed(m.efficiency(m.write));
            }
            out << std::setw(9) << number(m.read) << std::setw(9) << number(m.write)
                << std::setw(9) << number(m.copy) << std::setw(9) << fixed(m.peak_gb_s)
                << std::setw(13) << eff << std::setw(10) << number(m.latency_ns);
        }
        out << '\n';
    }
    bool allocations = false;
    for (const auto& m : r.memory) {
        if (m.id.rfind("alloc_", 0) != 0) continue;
        if (!allocations) out << "\nAllocate " << bytes(m.bytes) << " (us)";
        allocations = true;
        out << "   " << m.allocation << " " << (m.status == "ok" ? number(m.allocation_us) : m.reason);
    }
    if (allocations) out << '\n';
    out << "CUDA copy uses the runtime transfer API. SM rows use load/store kernels.\n"
        << "Cache levels are targets. Copy counts payload once and shows one efficiency.\n";
    for (const auto& m : r.memory) {
        if (m.status == "unsupported") out << "  " << m.path << " skipped   " << m.reason << '\n';
        else if (r.options.details)
            out << "  " << m.path << " / " << m.allocation << "   " << m.method
                << (m.peak_basis.empty() ? "" : "   peak from " + m.peak_basis) << '\n';
    }
}
} // namespace

void print_table(std::ostream& out, const Report& r, bool color) {
    Style style(color);
    hardware(out, r, style);
    if (!r.compute.empty()) compute_table(out, r, style);
    if (!r.memory.empty()) memory_table(out, r, style);
}
} // namespace tb
