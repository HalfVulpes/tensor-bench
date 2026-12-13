// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "bench.hpp"

namespace tb::cuda {
struct Backend final : tb::Backend {
    void run(Report&) override;
};
// The NVML handle stays open across tests. A snapshot is taken outside
// the timed section and stays unavailable on machines without NVML.
class Monitor {
    void* lib = nullptr;
    void* gpu = nullptr;
    bool initialized = false;
public:
    explicit Monitor(Device&);
    ~Monitor();
    Monitor(const Monitor&) = delete;
    Monitor& operator=(const Monitor&) = delete;
    Clocks snapshot() const;
    void link_fallback(Device&) const;
};
void compute(Report&, const Monitor&);
void memory(Report&, const Monitor&);
} // namespace tb::cuda
