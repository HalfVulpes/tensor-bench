// SPDX-License-Identifier: Apache-2.0
#include "common.cuh"
#include "numa.hpp"
#include "rates.hpp"
#include <cctype>
#include <dlfcn.h>
#include <iomanip>
#include <fstream>
#include <sstream>
#if __has_include(<nvml.h>)
#include <nvml.h>
#endif

namespace tb::cuda {
namespace {
int width(const std::string& text) {
    std::istringstream input(text);
    int n;
    return input >> n && n > 0 ? n : -1;
}
void pci_info(Device& d) {
    const std::string path = "/sys/bus/pci/devices/" + d.pci_id + "/";
    d.pci_device_id = read_line(path + "device");
    d.pci_vendor_id = read_line(path + "vendor");
    d.pci_subsystem_id = read_line(path + "subsystem_device");
    d.pci_subsystem_vendor_id = read_line(path + "subsystem_vendor");
    // Prefer the PCI endpoint capability. NVML's max link may also be
    // constrained by the host slot.
    d.pcie_max_gen = pcie_generation(read_line(path + "max_link_speed"));
    d.pcie_max_width = width(read_line(path + "max_link_width"));
}
#if __has_include(<nvml.h>)
std::string hex16(unsigned id) {
    std::ostringstream out;
    out << "0x" << std::hex << std::setw(4) << std::setfill('0') << (id & 0xffff);
    return out.str();
}
void nvml_info(Device& d, void* lib, nvmlDevice_t dev) {
    // Use optional entry points so a minimal container still runs the benchmark.
    auto scalar = [&](const char* name) {
        using Query = nvmlReturn_t (*)(nvmlDevice_t, unsigned*);
        auto fn = reinterpret_cast<Query>(dlsym(lib, name));
        unsigned n;
        return fn && fn(dev, &n) == NVML_SUCCESS && n ? int(n) : -1;
    };
    d.nvml_cuda_cores = scalar("nvmlDeviceGetNumGpuCores");
    if (d.memory_bus_bits <= 0) d.memory_bus_bits = scalar("nvmlDeviceGetMemoryBusWidth");
    if (d.pcie_max_gen < 0) d.pcie_max_gen = scalar("nvmlDeviceGetGpuMaxPcieLinkGeneration");
    if (d.pcie_max_width < 0) d.pcie_max_width = scalar("nvmlDeviceGetMaxPcieLinkWidth");
    auto pci = reinterpret_cast<decltype(&nvmlDeviceGetPciInfo_v3)>(dlsym(lib, "nvmlDeviceGetPciInfo_v3"));
    nvmlPciInfo_t ids{};
    if (pci && pci(dev, &ids) == NVML_SUCCESS) {
        if (ids.pciDeviceId && d.pci_device_id.empty()) {
            d.pci_vendor_id = hex16(ids.pciDeviceId);
            d.pci_device_id = hex16(ids.pciDeviceId >> 16);
        }
        if (ids.pciSubSystemId && d.pci_subsystem_id.empty()) {
            d.pci_subsystem_vendor_id = hex16(ids.pciSubSystemId);
            d.pci_subsystem_id = hex16(ids.pciSubSystemId >> 16);
        }
    }
    auto bios = reinterpret_cast<decltype(&nvmlDeviceGetVbiosVersion)>(dlsym(lib, "nvmlDeviceGetVbiosVersion"));
    char buffer[NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE]{};
    if (bios && bios(dev, buffer, sizeof buffer) == NVML_SUCCESS) d.vbios = buffer;
    auto virt = reinterpret_cast<decltype(&nvmlDeviceGetVirtualizationMode)>(
        dlsym(lib, "nvmlDeviceGetVirtualizationMode"));
    nvmlGpuVirtualizationMode_t mode;
    if (virt && virt(dev, &mode) == NVML_SUCCESS) {
        switch (mode) {
            case NVML_GPU_VIRTUALIZATION_MODE_NONE: d.virtualization = "None"; break;
            case NVML_GPU_VIRTUALIZATION_MODE_PASSTHROUGH: d.virtualization = "Passthrough"; break;
            case NVML_GPU_VIRTUALIZATION_MODE_VGPU: d.virtualization = "vGPU"; break;
            case NVML_GPU_VIRTUALIZATION_MODE_HOST_VGPU: d.virtualization = "Host vGPU"; break;
            case NVML_GPU_VIRTUALIZATION_MODE_HOST_VSGA: d.virtualization = "Host vSGA"; break;
            default: break;
        }
    }
    auto ecc = reinterpret_cast<decltype(&nvmlDeviceGetEccMode)>(dlsym(lib, "nvmlDeviceGetEccMode"));
    if (ecc) {
        nvmlEnableState_t active, pending;
        auto rc = ecc(dev, &active, &pending);
        if (rc == NVML_SUCCESS) d.ecc = active == NVML_FEATURE_ENABLED ? "Enabled" : "Disabled";
        else if (rc == NVML_ERROR_NOT_SUPPORTED) d.ecc = "Unsupported";
    }
    auto maximum = reinterpret_cast<decltype(&nvmlDeviceGetMaxClockInfo)>(
        dlsym(lib, "nvmlDeviceGetMaxClockInfo"));
    unsigned mhz;
    if (maximum && maximum(dev, NVML_CLOCK_MEM, &mhz) == NVML_SUCCESS && mhz)
        d.memory_max_mhz = int(mhz);
}
#endif
} // namespace

// Optional telemetry only. Bind by PCI address because CUDA_VISIBLE_DEVICES
// can make CUDA ordinals differ from NVML indices.
Monitor::Monitor(Device& d) {
#if __has_include(<nvml.h>)
    lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(dlsym(lib, "nvmlInit_v2"));
    auto finish = reinterpret_cast<decltype(&nvmlShutdown)>(dlsym(lib, "nvmlShutdown"));
    auto version = reinterpret_cast<decltype(&nvmlSystemGetDriverVersion)>(
        dlsym(lib, "nvmlSystemGetDriverVersion"));
    if (init && finish && init() == NVML_SUCCESS) {
        initialized = true;
        char driver[128]{};
        if (version && version(driver, sizeof driver) == NVML_SUCCESS) d.driver = driver;
        auto handle = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(
            dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        nvmlDevice_t dev;
        if (!handle || handle(d.pci_id.c_str(), &dev) != NVML_SUCCESS) return;
        gpu = dev;
        nvml_info(d, lib, dev);
#ifdef nvmlC2cModeInfo_v1
        auto mode = reinterpret_cast<decltype(&nvmlDeviceGetC2cModeInfoV)>(
            dlsym(lib, "nvmlDeviceGetC2cModeInfoV"));
        nvmlC2cModeInfo_v1_t info{};
        if (mode && mode(dev, &info) == NVML_SUCCESS) d.c2c = info.isC2cEnabled != 0;
#endif
    }
#else
    (void)d;
#endif
}

Monitor::~Monitor() {
#if __has_include(<nvml.h>)
    if (initialized) reinterpret_cast<decltype(&nvmlShutdown)>(dlsym(lib, "nvmlShutdown"))();
    if (lib) dlclose(lib);
#endif
}

void Monitor::link_fallback(Device& d) const {
#if __has_include(<nvml.h>)
    if (!gpu) return;
    auto gen = reinterpret_cast<decltype(&nvmlDeviceGetCurrPcieLinkGeneration)>(
        dlsym(lib, "nvmlDeviceGetCurrPcieLinkGeneration"));
    auto lanes = reinterpret_cast<decltype(&nvmlDeviceGetCurrPcieLinkWidth)>(
        dlsym(lib, "nvmlDeviceGetCurrPcieLinkWidth"));
    auto dev = static_cast<nvmlDevice_t>(gpu);
    unsigned n;
    if (d.pcie_gen < 0 && gen && gen(dev, &n) == NVML_SUCCESS) d.pcie_gen = int(n);
    if (d.pcie_width < 0 && lanes && lanes(dev, &n) == NVML_SUCCESS) d.pcie_width = int(n);
#else
    (void)d;
#endif
}

Clocks Monitor::snapshot() const {
    Clocks c;
#if __has_include(<nvml.h>)
    if (!gpu) return c;
    auto clock = reinterpret_cast<decltype(&nvmlDeviceGetClockInfo)>(dlsym(lib, "nvmlDeviceGetClockInfo"));
    unsigned value;
    auto dev = static_cast<nvmlDevice_t>(gpu);
    if (clock && clock(dev, NVML_CLOCK_SM, &value) == NVML_SUCCESS) c.sm_mhz = int(value);
    if (clock && clock(dev, NVML_CLOCK_MEM, &value) == NVML_SUCCESS) c.memory_mhz = int(value);
#endif
    return c;
}

namespace {
std::string cpu_model() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    for (std::string line; std::getline(cpuinfo, line); ) {
        if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
            auto p = line.find(": ");
            if (p != std::string::npos) return line.substr(p + 2);
        }
    }
    return {};
}
std::string pci_address(int index) {
    char id[32]{};
    CUDA_CHECK(cudaDeviceGetPCIBusId(id, sizeof id, index));
    std::string result(id);
    for (auto& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return result;
}
int host_node(int index) {
    int node = -1;
    if (cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId, index) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return node;
}
std::string uuid(const cudaUUID_t& value) {
    std::ostringstream s;
    s << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s << '-';
        s << std::setw(2) << (value.bytes[i] & 255);
    }
    return s.str();
}
} // namespace

void Backend::run(Report& r) {
    r.backend = "nvidia-cuda";
    auto& d = r.device;
    d.index = r.options.device;
    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (!count) throw std::runtime_error("no visible CUDA devices");
    if (d.index >= count || r.options.peer >= count)
        throw std::invalid_argument("device index outside visible CUDA range 0.." + std::to_string(count-1));
    d.pci_id = pci_address(d.index);
    r.numa = locate_node(d.pci_id, host_node(d.index));
    bind_numa(r.numa, r.options.numa);
    CUDA_CHECK(cudaSetDevice(d.index));
    if (r.options.peer >= 0) {
        r.peer_pci_id = pci_address(r.options.peer);
        r.peer_node = locate_node(r.peer_pci_id, host_node(r.options.peer)).node;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, d.index));
    d.sm = 10 * prop.major + prop.minor;
    if (d.sm < 50 && r.options.suite != "info")
        throw std::runtime_error("benchmark kernels require SM 5.0 or later");
    d.name = prop.name;
    d.uuid = uuid(prop.uuid);
    d.multiprocessors = prop.multiProcessorCount;
    d.memory_bytes = prop.totalGlobalMem;
    d.l2_bytes = prop.l2CacheSize;
    d.ats = prop.pageableMemoryAccess && prop.pageableMemoryAccessUsesHostPageTables;
    CUDA_CHECK(cudaDriverGetVersion(&d.driver_api));
    CUDA_CHECK(cudaRuntimeGetVersion(&d.runtime));
    d.toolkit = CUDART_VERSION;
    r.cpu = cpu_model();
    r.os_kernel = read_line("/proc/sys/kernel/osrelease");
    d.integrated = prop.integrated;
    d.memory_bus_bits = prop.memoryBusWidth;
    d.ecc = prop.ECCEnabled ? "Enabled" : "Off or unsupported";
    pci_info(d);
    Monitor monitor(d);
    int khz;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, d.index) == cudaSuccess) {
        if (khz > 0) d.sm_reference_khz = khz;
    } else cudaGetLastError();
    // Datacenter SMs can report selectors even with a single stock rate.
    if (has_tensor_rate_selector(d.sm)) d.issue_rates = read_issue_rates(d.pci_id);
    if (d.memory_max_mhz < 0) {
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, d.index) == cudaSuccess)
            d.memory_max_mhz = khz / 1000;
        else cudaGetLastError();
    }
    describe_device(d);
    if (r.options.suite == "all" || r.options.suite == "compute") {
        compute(r, monitor);
        cross_check_rates(r);
    }
    if (r.options.suite == "all" || r.options.suite == "memory" || r.options.suite == "copy")
        memory(r, monitor);
    d.memory_clock_mhz = monitor.snapshot().memory_mhz;
    if (d.memory_clock_mhz > 0) d.memory_clock_source = "NVML snapshot";
    for (const auto& m : r.memory) {
        if (m.id == "device" && m.bandwidth_clock_mhz > 0) {
            d.memory_clock_mhz = m.bandwidth_clock_mhz;
            d.memory_clock_source = "NVML after VRAM bandwidth";
        }
    }
    const std::string path = "/sys/bus/pci/devices/" + d.pci_id + "/";
    d.link_speed = read_line(path + "current_link_speed");
    d.link_width = read_line(path + "current_link_width");
    d.pcie_gen = pcie_generation(d.link_speed);
    d.pcie_width = width(d.link_width);
    monitor.link_fallback(d);
    bandwidth_limits(d);
    for (auto& m : r.memory) memory_rates(d, m);
}
} // namespace tb::cuda
