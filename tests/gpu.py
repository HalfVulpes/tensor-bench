# SPDX-License-Identifier: Apache-2.0
"""Check a real report: tensor-bench --json | python3 tests/gpu.py"""
import json
import math
import statistics
import sys

report = json.load(sys.stdin)
assert report["schema_version"] == 1 and report["status"] == "ok", report.get("error")
settings = report["config"]
assert report["backend"] == "nvidia-cuda"
device = report["device"]
assert {"architecture", "pci_device_id", "pci_subsystem_id", "cuda_cores", "tensor_cores",
        "memory_bus_width_bits", "memory_clock_mhz", "memory_data_rate_gbps", "pcie_max_gen",
        "pcie_max_width", "pcie_current_gen", "pcie_current_width", "ecc", "virtualization",
        "vbios", "sm_reference_khz", "sm_reference_mhz", "fuse_values"} <= device.keys()
assert settings["sm_reference_source"] == "cudaDevAttrClockRate"
ref_khz = device["sm_reference_khz"]
if ref_khz is not None:
    assert ref_khz > 0 and math.isclose(device["sm_reference_mhz"], ref_khz / 1000)
else:
    assert device["sm_reference_mhz"] is None
fuses = device["fuse_values"]
for name in ("fmla16", "fmla32", "dp", "ffma", "imla0", "imla1", "imla2", "imla3",
             "imla4", "fp16", "fp32", "dfma", "dmla", "ctrl0", "ctrl1"):
    code = fuses[name]
    assert code is None or (type(code) is int and 0 <= code <= 7), (name, code)
throttle = device["throttle_ctrl"]
if throttle is not None:
    assert throttle["mask"] is not None or throttle["credit"] is not None
    for name in ("mask", "credit"):
        value = throttle[name]
        assert value is None or (type(value) is int and 0 <= value <= 0xffffffff), (name, value)
if device["memory_theoretical_GB_s"]:
    assert math.isclose(device["memory_clock_mhz"] * 0.002, device["memory_data_rate_gbps"])
    assert math.isclose(device["memory_bus_width_bits"] / 8 * device["memory_data_rate_gbps"],
                        device["memory_theoretical_GB_s"])
if settings["suite"] in ("info", "memory", "copy"):
    assert not report["compute"]
if settings["suite"] in ("info", "compute"):
    assert not report["memory"]


def check(metric, count=None):
    samples = metric["samples"]
    assert len(samples) == (settings["samples"] if count is None else count)
    assert all(math.isfinite(x) and x > 0 for x in samples)
    assert math.isclose(metric["mean"], statistics.mean(samples))
    assert math.isclose(metric["median"], statistics.median(samples))
    assert metric["min"] == min(samples) and metric["max"] == max(samples)


compute = {(row["unit"], row["input"], row["accumulator"]): row for row in report["compute"]}
assert len(compute) == len(report["compute"])
active = [row for row in compute.values() if row["status"] == "ok"]
duration = settings["compute_duration_s"]
assert math.isclose(settings["compute_timed_s"],
                    sum(sum(row["elapsed_ms"]["samples"]) for row in active) / 1000)
if settings["suite"] in ("compute", "all"):
    assert compute["vector", "FP32", "FP32"]["status"] == "ok"
    if device["sm"] == 61 or device["sm"] >= 70:
        row = compute["vector", "INT8", "INT32"]
        assert row["status"] == "ok" and row["instruction"].startswith("dp4a.")
    if device["tensor_profile"] == "none":
        assert all(row["status"] == "unsupported" for row in compute.values() if row["unit"] == "tensor")
    elif device["sm"] == 70:
        for acc in ("FP32", "FP16"):
            row = compute["tensor", "FP16", acc]
            assert row["status"] == "ok" and row["instruction"].startswith("mma.")
        assert compute["tensor", "INT8", "INT32"]["status"] == "unsupported"
    elif device["sm"] == 72:
        row = compute["tensor", "FP16", "FP32"]
        assert row["status"] == "ok" and row["instruction"].startswith("mma.")
        row = compute["tensor", "INT8", "INT32"]
        assert row["status"] == "ok" and row["instruction"].startswith("wmma.")
    elif device["sm"] >= 75:
        row = compute["tensor", "INT8", "INT32"]
        assert row["status"] == "ok" and row["instruction"].startswith("mma.")
    for acc in ["INT8", "INT16"]:
        assert compute["vector", "INT8", acc]["implementation"] == "emulated"
for key, row in compute.items():
    if row["status"] == "unsupported":
        assert row["reason"] and row["throughput"] is None
        continue
    assert row["status"] == "ok"
    assert row["library"] and row["instruction"] and row["kernel"]
    count = row["sample_count"]
    if duration:
        assert count >= settings["samples"]
        assert sum(row["elapsed_ms"]["samples"]) >= 1000 * duration / len(active) - 1e-6
    else:
        assert count == settings["samples"]
    check(row["throughput"], count)
    check(row["elapsed_ms"], count)
    check(row["kernel_elapsed_ms"], count)
    assert row["timer"] == "globaltimer_block_envelope"
    assert row["elapsed_ms"]["mean"] <= row["kernel_elapsed_ms"]["mean"] * 1.01 + 0.001
    assert math.prod(row[k] for k in ("blocks", "threads_per_block", "iterations", "unroll",
                                     "independent_chains", "ops_per_thread_step")) == row["operations_per_sample"]
    if row["unit"] == "tensor" and row["build_sass"]:
        assert "MMA" in row["build_sass"], row
    if row["kernel"] == "I8Dot" and row["build_sass"]:
        assert "IDP" in row["build_sass"], row
    inst = row["instruction_throughput"]
    check(inst["ginst_s"], count)
    steps = row["operations_per_sample"] // row["ops_per_thread_step"] // 32
    assert inst["instructions_per_sample"] == steps * inst["instructions_per_step"]
    assert math.isclose(inst["ops_per_instruction"] * inst["instructions_per_sample"],
                        row["operations_per_sample"])
    if row["sm_clock_mhz"]:
        check(row["sm_clock_mhz"], count)
        check(inst["instructions_per_sm_cycle"], count)
        check(inst["ops_per_sm_cycle"], count)
    if row["sm_clock_mhz"] and ref_khz:
        delta = row["sm_clock_mhz"]["mean"] - ref_khz / 1000
        assert math.isclose(row["clock_delta_mhz"], delta, abs_tol=1e-8)
        assert math.isclose(row["clock_delta_pct"], 100 * delta / (ref_khz / 1000), abs_tol=1e-8)
    else:
        assert row["clock_delta_mhz"] is None and row["clock_delta_pct"] is None
    peak = row["theoretical_throughput"]
    rate = row["sm_rate"]
    comparison = row["rate_check"]
    if comparison:
        assert comparison["basis"] in ("ops_per_sm_cycle", "throughput")
        assert comparison["anchor"] and comparison["scale"] > 0
        observed = comparison["observed_ratio"]
        assert 0 < observed <= 1 + 1e-9
        assert math.isclose(observed * comparison["estimated_full_throughput"],
                            row["throughput"]["median"])
        inferred = comparison["inferred_sm_rate"]
        status = comparison["status"]
        if inferred is None:
            assert status == "inconclusive"
        else:
            assert inferred in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125)
            assert 0.8 - 1e-9 <= observed / inferred <= 1.2 + 1e-9
            assert status in ("match", "conflict", "inferred")
            assert (inferred != rate) == (status == "conflict")
        normalized = []
        for other in compute.values():
            comp = other["rate_check"]
            if other["unit"] == row["unit"] and comp:
                assert comp["basis"] == comparison["basis"]
                metric = (other["throughput"] if comp["basis"] == "throughput" else
                          other["instruction_throughput"]["ops_per_sm_cycle"])
                normalized.append(metric["median"] / comp["scale"])
                if other is row:
                    current = normalized[-1]
        assert len(normalized) >= 2 and math.isclose(observed, current / max(normalized))
    if rate is None:
        assert row["rate_limited"] is None and row["rate_divisor"] is None
    else:
        assert row["rate_source"] and 0 < rate <= 1
        if row["rate_source"] == "measured ratio":
            assert comparison["status"] == "inferred" and rate == comparison["inferred_sm_rate"]
        else:
            assert row["unit"] == "tensor" or row["kernel"] == "F32"
            assert math.isclose(rate, row["peak_ops_per_sm_cycle"] / row["sm_max_ops_per_sm_cycle"])
            source = row["rate_source"]
            if source.startswith("RM "):
                channel = source[3:].lower()
                assert (channel == "ffma") == (row["unit"] == "vector")
                code = fuses[channel]
                if device["sm"] in (120, 121):
                    assert code in (0, 3) and rate == (1 if code == 0 else 0.5), key
                else:
                    assert code in range(6) and rate == 1 / (1 << code), key
            else:
                assert source == "same-SM table"
        assert math.isclose(row["rate_divisor"], 1 / rate)
        assert row["rate_limited"] is (rate < 1)
    if peak is None:
        assert row["efficiency_pct"] is None and row["peak_basis"]
    else:
        check(peak, count)
        assert math.isclose(peak["mean"], row["peak_ops_per_sm_cycle"] *
                            device["multiprocessors"] * row["sm_clock_mhz"]["mean"] / 1e6)
        assert math.isclose(row["efficiency_pct"], 100 * row["throughput"]["mean"] / peak["mean"])
    for i, (value, ms) in enumerate(zip(row["throughput"]["samples"], row["elapsed_ms"]["samples"])):
        assert math.isclose(row["operations_per_sample"] / ms / 1e9, value), key
        ginst = inst["ginst_s"]["samples"][i]
        assert math.isclose(inst["instructions_per_sample"] / ms / 1e6, ginst)
        if row["sm_clock_mhz"]:
            clocks = device["multiprocessors"] * row["sm_clock_mhz"]["samples"][i]
            if peak:
                assert math.isclose(peak["samples"][i], clocks * row["peak_ops_per_sm_cycle"] / 1e6)
            assert math.isclose(inst["instructions_per_sm_cycle"]["samples"][i], ginst * 1e3 / clocks)
            assert math.isclose(inst["ops_per_sm_cycle"]["samples"][i], value * 1e6 / clocks)
memory = {row["id"]: row for row in report["memory"]}
assert len(memory) == len(report["memory"])
copies = {"h2d_pinned", "d2h_pinned", "h2d_pageable", "d2h_pageable", "d2d"}
if report["peer"] is not None:
    copies.add("p2p_copy")
if settings["suite"] == "copy":
    assert memory.keys() == copies
if settings["suite"] in ("memory", "all"):
    assert copies <= memory.keys()
    assert {"l1", "l2", "device", "host", "d2d", "mapped", "ats", "alloc_device",
            "alloc_pinned", "alloc_host", "h2d_pinned", "d2h_pinned",
            "h2d_pageable", "d2h_pageable"} <= memory.keys()
    assert (report["peer"] is not None) == ("p2p" in memory)
for key, row in memory.items():
    expected_engine = ("CUDA copy" if key in copies else "Allocator" if key.startswith("alloc_")
                       else "CPU" if key == "host" else "SM")
    assert row["engine"] == expected_engine, key
    if row["status"] == "unsupported":
        assert row["reason"]
        continue
    assert row["status"] == "ok" and row["working_set_bytes"] > 0 and row["method"]
    assert row["latency_ns"] or row["allocation_us"]
    if key in copies:
        assert row["copy_GB_s"] and not row["read_GB_s"] and not row["write_GB_s"]
        assert row["latency_kind"] == "synchronized_4B_copy"
    if row["latency_ns"]:
        assert row["latency_kind"] in ("cpu_dependent_load", "gpu_dependent_load", "synchronized_4B_copy")
    for metric in ("read", "write", "copy"):
        score = row[metric + "_GB_s"]
        efficiency = row[metric + "_efficiency_pct"]
        if score and row["theoretical_GB_s"]:
            assert math.isclose(efficiency, score["median"] / row["theoretical_GB_s"] * 100)
        else:
            assert efficiency is None
    for name in ("read_GB_s", "write_GB_s", "copy_GB_s", "latency_ns", "allocation_us"):
        if row[name] is not None:
            check(row[name])
print("Verified", len(compute), "compute cases and", len(memory), "memory cases")
