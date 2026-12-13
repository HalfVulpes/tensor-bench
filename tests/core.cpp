// SPDX-License-Identifier: Apache-2.0
#include "bench.hpp"
#include "numa.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <unistd.h>

#define REQUIRE(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while(0)

namespace {
template<class Function> void rejects(Function f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected an exception");
}

void test_numa() {
    namespace fs = std::filesystem;
    using namespace tb;
    REQUIRE(parse_cpu_list("0-2,5,7-8") == std::vector<int>({0, 1, 2, 5, 7, 8}));
    REQUIRE(format_cpu_list(parse_cpu_list("1,3-5,1024-1026")) == "1,3-5,1024-1026");
    for (auto s : {"-1", "3-2", "4d", "1-2,2", "1,", "1--2", "2147483648"})
        REQUIRE(parse_cpu_list(s).empty());
    auto dir = fs::temp_directory_path() / ("tb-test-" + std::to_string(getpid()));
    REQUIRE(fs::create_directory(dir));
    auto pci = dir / "bus/pci/devices/0000:ab:00.0/numa_node";
    auto online = dir / "devices/system/node/online";
    fs::create_directories(pci.parent_path());
    fs::create_directories(online.parent_path());
    std::ofstream(online) << "0-1\n";
    std::ofstream(pci) << "-1\n";
    auto lookup = [&](int hint) { return locate_node("0000:ab:00.0", hint, dir.string()); };
    auto unknown = lookup(-1);
    REQUIRE(unknown.node == -1);
    bind_numa(unknown, "off");
    REQUIRE(unknown.warnings.empty());
    bind_numa(unknown, "auto");
    REQUIRE(!unknown.bound && unknown.warnings.size() == 1);
    rejects([&] { bind_numa(unknown, "strict"); });
    std::ofstream(online) << "0\n";
    REQUIRE(lookup(-1).node == 0 && lookup(-1).source == "single online node");
    std::ofstream(pci) << "1\n";
    REQUIRE(lookup(-1).node == 1);
    REQUIRE(lookup(0).node == 0);
    fs::remove_all(dir);
}

void test_report() {
    tb::Report r;
    r.device.name = "GPU\n\"1\"\\";
    r.options.warmup = 2;
    r.options.samples = 4;
    int n = 0;
    auto v = tb::sample(r.options, [&] { return ++n; });
    REQUIRE(n == 6 && v.samples.size() == 4 && v.median() == 4.5);
    v.add(1);
    REQUIRE(v.median() == 4);
    rejects([&] { v.add(0); });
    rejects([&] { v.add(std::numeric_limits<double>::infinity()); });
    rejects([&] { v.add(std::numeric_limits<double>::quiet_NaN()); });
    for (auto unit : {"vector", "tensor"}) {
        tb::Compute c;
        c.input = "INT8";
        c.unit = unit;
        c.accumulator = "INT32";
        c.throughput = v;
        r.compute.push_back(c);
    }
    tb::Memory m;
    m.id = "test";
    m.read = v;
    r.memory.push_back(m);
    std::ostringstream json, table;
    tb::print_json(json, r);
    tb::print_table(table, r, false);
    REQUIRE(json.str().find("GPU\\u000a\\\"1\\\"\\\\") != std::string::npos);
    REQUIRE(json.str().find("\"write_GB_s\":null") != std::string::npos);
    REQUIRE(json.str().find("\"median\":4") != std::string::npos);
    for (auto word : {"Vector", "Tensor", "INT8", "INT32", "COMPUTE", "MEMORY"})
        REQUIRE(table.str().find(word) != std::string::npos);
    REQUIRE(!r.failed());
    r.memory[0].status = "unsupported";
    REQUIRE(!r.failed());
    r.compute[1].status = "error";
    REQUIRE(r.failed());
}
} // namespace

int main() {
    test_numa();
    test_report();
    auto defaults = tb::parse(0, nullptr);
    REQUIRE(defaults.device == 0 && defaults.peer == -1 && defaults.numa == "auto");
    REQUIRE(defaults.duration_s == 60);
    char name[] = "tb", quick[] = "--quick", samples[] = "--samples", seven[] = "7";
    char* args[] = {name, samples, seven, quick};
    auto opt = tb::parse(4, args);
    REQUIRE(opt.samples == 7 && opt.warmup == 1 && opt.duration_s == 0);
    REQUIRE(tb::parse(3, args).duration_s == 0);
    char duration[] = "--duration", two[] = "2";
    char* timed[] = {name, duration, two, quick};
    REQUIRE(tb::parse(4, timed).duration_s == 2);
    char* fast[] = {name, quick};
    REQUIRE(tb::parse(2, fast).duration_s == 0);
    char suite[] = "--suite", copy[] = "copy";
    char* transfers[] = {name, suite, copy};
    REQUIRE(tb::parse(3, transfers).suite == "copy");
    std::cout << "Core tests passed\n";
}
