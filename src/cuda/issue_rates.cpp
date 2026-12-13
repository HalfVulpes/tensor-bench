// SPDX-License-Identifier: Apache-2.0 AND MIT
#include "rates.hpp"
#include <cstdio>
#include <fcntl.h>
#include <iterator>
#include <sys/ioctl.h>
#include <unistd.h>

namespace tb::cuda {
namespace {
// Linux NVIDIA Resource Manager ABI. Only temporary handles and GET commands.
// See NVIDIA/open-gpu-kernel-modules: nv-ioctl.h, nv_escape.h, nvos.h,
// cl0080.h, ctrl0000gpu.h and ctrl2080gr.h. See NOTICE for attribution.
using U32 = uint32_t;
struct File {
    int fd;
    explicit File(const char* path) : fd(open(path, O_RDWR | O_CLOEXEC)) {}
    ~File() { if (fd >= 0) close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

struct Card {
    uint8_t valid, reserved[3];
    U32 domain;
    uint8_t bus, slot, function, pad;
    uint16_t vendor, device;
    U32 id, irq;
    uint64_t regions[4];
    U32 minor;
    char name[10];
};
struct Alloc {
    U32 root, parent, handle, cls;
    uint64_t params, rights;
    U32 size, flags, status;
};
struct Control {
    U32 client, target, command, flags;
    uint64_t params;
    U32 size, status;
};
struct DeviceParams {
    U32 instance, share, client, target, flags;
    uint64_t size, start, limit;
    U32 mode;
};
struct GpuInfo {
    U32 id, flags, device, subdevice, sli, board, gpu, numa;
};
static_assert(sizeof(Card) == 72 && sizeof(Alloc) == 48 && sizeof(Control) == 32);
static_assert(sizeof(DeviceParams) == 56 && sizeof(rm::SelectorsV1) == 32 && sizeof(rm::SelectorsV2) == 2044);

U32 allocate(int fd, U32 root, U32 parent, U32 cls, void* params, U32 size) {
    Alloc a{root, parent, 0, cls, reinterpret_cast<uintptr_t>(params), 0, size, 0, 0};
    if (ioctl(fd, _IOWR('F', 0x2b, Alloc), &a) != 0 || a.status) return 0;
    return a.handle;
}

template<typename T>
bool query(int fd, U32 client, U32 target, U32 command, T& params) {
    Control c{client, target, command, 0, reinterpret_cast<uintptr_t>(&params), sizeof(T), 0};
    return ioctl(fd, _IOWR('F', 0x2a, Control), &c) == 0 && c.status == 0;
}
} // namespace

void rm::parse_selectors(IssueRates& rates, const SelectorsV2& v2) {
    static constexpr int IssueRates::*fields[] = {
        &IssueRates::fmla16, &IssueRates::dp, &IssueRates::fmla32, &IssueRates::ffma,
        &IssueRates::imla0, &IssueRates::imla1, &IssueRates::imla2, &IssueRates::imla3,
        &IssueRates::imla4, &IssueRates::fp16, &IssueRates::fp32, &IssueRates::dfma,
        &IssueRates::dmla, &IssueRates::ctrl0, &IssueRates::ctrl1
    };
    if (v2.count > std::size(v2.entries)) return;
    for (U32 i = 0; i < v2.count; ++i) {
        const auto [index, data] = v2.entries[i];
        if (index < std::size(fields) && data <= 7) rates.*fields[index] = int(data);
    }
}

void rm::backfill_selectors(IssueRates& rates, const SelectorsV1& v1) {
    auto fill = [](int& field, uint8_t data) {
        if (field < 0 && data <= 7) field = data;
    };
    fill(rates.imla0, v1.imla0);
    fill(rates.fmla16, v1.fmla16);
    fill(rates.dp, v1.dp);
    fill(rates.fmla32, v1.fmla32);
    fill(rates.ffma, v1.ffma);
    fill(rates.imla1, v1.imla1);
    fill(rates.imla2, v1.imla2);
    fill(rates.imla3, v1.imla3);
    fill(rates.imla4, v1.imla4);
}

void rm::parse_throttle(IssueRates& rates, const SelectorsV2& ctrl) {
    if (ctrl.count > std::size(ctrl.entries)) return;
    for (U32 i = 0; i < ctrl.count; ++i) {
        const auto [index, data] = ctrl.entries[i];
        if (index == 0) rates.throttle_mask = data;
        if (index == 1) rates.throttle_credit = data;
    }
}

IssueRates read_issue_rates(const std::string& pci_id) {
    File ctl("/dev/nvidiactl");
    Card cards[32]{};
    if (ctl.fd < 0 || ioctl(ctl.fd, _IOWR('F', 200, decltype(cards)), cards) != 0) return {};
    for (const auto& card : cards) {
        if (!card.valid) continue;
        char name[48];
        std::snprintf(name, sizeof name, "%04x:%02x:%02x.%x", card.domain, card.bus, card.slot, card.function);
        if (name != pci_id) continue;
        // CUDA ordinals, Linux minors and RM device instances can all differ.
        std::snprintf(name, sizeof name, "/dev/nvidia%u", card.minor);
        File gpu(name);
        if (gpu.fd < 0) return {};
        U32 client = allocate(ctl.fd, 0, 0, 0x41, nullptr, 0);
        GpuInfo info{};
        info.id = card.id;
        if (!client || !query(ctl.fd, client, client, 0x205, info)) return {};
        DeviceParams params{};
        params.instance = info.device;
        U32 device = allocate(ctl.fd, client, client, 0x80, &params, sizeof params);
        if (!device) return {};
        U32 sub = allocate(ctl.fd, client, device, 0x2080, &info.subdevice, sizeof info.subdevice);
        if (!sub) return {};
        // NV2080_CTRL_CMD_GR_GET_SM_ISSUE_RATE_MODIFIER_V2 returns index/value
        // pairs. A zero input count requests every selector the driver knows.
        IssueRates rates;
        rm::SelectorsV2 v2{};
        if (query(ctl.fd, client, sub, 0x2080123c, v2)) rm::parse_selectors(rates, v2);
        // V1 also supplies DP on Blackwell when a successful V2 reply omits it.
        rm::SelectorsV1 v1{};
        if (query(ctl.fd, client, sub, 0x20801230, v1)) rm::backfill_selectors(rates, v1);
        // THROTTLE_CTRL uses the same list layout. An unsupported GET (0x56)
        // leaves both words unavailable, distinct from a successful zero mask.
        rm::SelectorsV2 ctrl{};
        if (query(ctl.fd, client, sub, 0x2080123d, ctrl)) rm::parse_throttle(rates, ctrl);
        return rates;
    }
    return {};
}
} // namespace tb::cuda
