// SPDX-License-Identifier: Apache-2.0 AND MIT
#pragma once
#include "bench.hpp"

namespace tb::cuda {
inline constexpr bool has_tensor_rate_selector(int sm) {
    return sm >= 75;
}
IssueRates read_issue_rates(const std::string& pci_id);

// GET response layouts from NVIDIA ctrl2080gr.h (see NOTICE). Keeping the
// decoders separate from ioctl lets the CPU tests replay partial replies.
namespace rm {
struct SelectorsV1 {
    uint64_t route[2];
    uint8_t imla0, fmla16, dp, fmla32, ffma, imla1, imla2, imla3, imla4;
};
struct SelectorsV2 {
    uint32_t count;
    struct { uint32_t index, data; } entries[255];
};
void parse_selectors(IssueRates&, const SelectorsV2&);
void backfill_selectors(IssueRates&, const SelectorsV1&);
void parse_throttle(IssueRates&, const SelectorsV2&);
} // namespace rm

// Pure calculations kept independent of the CUDA runtime for offline tests.
int pcie_generation(const std::string& speed);
void describe_device(Device&);
void bandwidth_limits(Device&);
void compute_rates(const Device&, Compute&);
void cross_check_rates(Report&);
void memory_rates(const Device&, Memory&);
} // namespace tb::cuda
