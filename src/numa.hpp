// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "bench.hpp"

namespace tb {
std::vector<int> parse_cpu_list(const std::string&);
std::string format_cpu_list(const std::vector<int>&);
std::string read_line(const std::string& path);
Numa locate_node(const std::string& pci_id, int host_node, const std::string& sys = "/sys");
void bind_numa(Numa&, const std::string& mode);
} // namespace tb
