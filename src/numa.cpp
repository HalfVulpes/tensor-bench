// SPDX-License-Identifier: Apache-2.0
#include "numa.hpp"
#include <cerrno>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace tb {
std::string read_line(const std::string& path) {
    std::ifstream input(path);
    std::string s;
    std::getline(input, s);
    return s;
}

std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> result;
    const char *p = s.data(), *end = p + s.size();
    auto number = [&]() {
        int n = -1;
        auto [next, ec] = std::from_chars(p, end, n);
        if (ec != std::errc() || n < 0 || n > 1048575) return -1;
        p = next;
        return n;
    };
    while (p < end) {
        int first = number(), last = first;
        if (p < end && *p == '-') { ++p; last = number(); }
        if (first < 0 || first > last || (!result.empty() && first <= result.back())) return {};
        for (int i = first; i <= last; ++i) result.push_back(i);
        if (p == end) break;
        if (*p++ != ',' || p == end) return {};
    }
    return result;
}

std::string format_cpu_list(const std::vector<int>& ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) {
        size_t j = i;
        while (i + 1 < ids.size() && ids[i+1] == ids[i] + 1) ++i;
        if (j) s += ',';
        s += std::to_string(ids[j]);
        if (i > j) s += "-" + std::to_string(ids[i]);
    }
    return s;
}

Numa locate_node(const std::string& pci_id, int host_node, const std::string& sys) {
    Numa n;
    const auto pci = parse_cpu_list(read_line(sys + "/bus/pci/devices/" + pci_id + "/numa_node"));
    const auto online = parse_cpu_list(read_line(sys + "/devices/system/node/online"));
    if (host_node >= 0) {
        n.node = host_node;
        n.source = "cudaDevAttrHostNumaId";
    } else if (pci.size() == 1) {
        n.node = pci.front();
        n.source = "pci/numa_node";
    } else if (online.size() == 1) {
        n.node = online.front();
        n.source = "single online node";
    }
    return n;
}

namespace {
// Linux may have more possible CPUs than CPU_SETSIZE, even under a small cpuset.
std::string pin(pid_t tid, const std::vector<int>& local) {
    constexpr size_t bits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> mask(CPU_SETSIZE / bits);
    auto ptr = [&] { return reinterpret_cast<cpu_set_t*>(mask.data()); };
    auto bytes = [&] { return mask.size() * sizeof(unsigned long); };
    while (sched_getaffinity(tid, bytes(), ptr()) < 0) {
        if (errno != EINVAL || mask.size() * bits >= 1048576) return {};
        mask.resize(mask.size() * 2);
    }
    std::vector<int> allowed;
    for (int cpu : local)
        if (CPU_ISSET_S(cpu, bytes(), ptr())) allowed.push_back(cpu);
    if (allowed.empty()) return {};
    CPU_ZERO_S(bytes(), ptr());
    for (int cpu : allowed) CPU_SET_S(cpu, bytes(), ptr());
    if (sched_setaffinity(tid, bytes(), ptr()) < 0) return {};
    return format_cpu_list(allowed);
}
} // namespace

void bind_numa(Numa& n, const std::string& mode) {
    if (mode == "off") return;
    auto warn = [&](const std::string& msg) {
        if (mode == "strict") throw std::runtime_error("NUMA: " + msg);
        n.warnings.push_back(msg);
    };
    if (n.node < 0) {
        warn("GPU host NUMA node unknown, CPU and memory are unbound");
        return;
    }
    const auto local = parse_cpu_list(read_line("/sys/devices/system/node/node" +
                                              std::to_string(n.node) + "/cpulist"));
    n.cpus = pin(0, local);
    n.bound = !n.cpus.empty();
    if (!n.bound) warn("could not bind benchmark thread to local CPUs within the allowed cpuset");
    // Threads created after this point inherit affinity. CUDA discovery can
    // already have created helpers, so restrict those independently as well.
    std::error_code ec;
    std::filesystem::directory_iterator it("/proc/self/task", ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        const int tid = std::stoi(it->path().filename().string());
        if (tid != getpid() && pin(tid, local).empty() && errno != ESRCH)
            warn("could not bind helper thread " + std::to_string(tid));
    }
    if (ec) warn("cannot enumerate existing helper threads");
    constexpr size_t bits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> nodes(n.node / bits + 1);
    nodes[n.node / bits] |= 1UL << (n.node % bits);
    if (syscall(SYS_set_mempolicy, MPOL_BIND, nodes.data(), nodes.size() * bits + 1) == 0)
        n.memory_policy = "MPOL_BIND";
    else
        warn(std::string("set_mempolicy(MPOL_BIND) failed: ") + std::strerror(errno));
}
} // namespace tb
