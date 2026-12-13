// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "bench.hpp"

namespace tb::cuda {
inline bool has_tensor_rate_selector(int sm) {
    return sm == 75 || sm == 86 || sm == 89 || sm == 120 || sm == 121;
}
IssueRates read_issue_rates(const std::string& pci_id);
// Pure calculations kept independent of the CUDA runtime for offline tests.
int pcie_generation(const std::string& speed);
void describe_device(Device&);
void bandwidth_limits(Device&);
void compute_rates(const Device&, Compute&);
void cross_check_rates(Report&);
void memory_rates(const Device&, Memory&);
} // namespace tb::cuda
