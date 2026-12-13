# SPDX-License-Identifier: Apache-2.0
"""Check the SASS audit itself and the GPU memory kernels without a GPU."""
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sass import INSTRUCTION, audit, scan


def sample(extra="", count=32):
    body = ["CS2R R0, SR_GLOBALTIMERLO", "MOV R1, RZ"]
    body += ["HMMA.16816.F32 R8, R12, R16, R8"] * count
    if extra:
        body.append(extra)
    body += ["@P0 BRA 0x20", "CS2R R0, SR_GLOBALTIMERLO", "STG.E [R0], R1"]
    return "\n".join(f"/*{i * 16:04x}*/  {op} ;" for i, op in enumerate(body))


def test_audit():
    assert audit("MF16", sample()) == "HMMA.16816.F32"
    assert audit("MF16", sample().replace("@P0 BRA", "BRA.U UP0,")) == "HMMA.16816.F32"
    padded = sample().replace("/*0020*/", "/*0020*/ NOP ;\n" * 20 + "/*0020*/")
    assert "extra instructions" in audit("MF16", padded)
    for extra in ("MOV R4, c[0x0][0x168]", "LDC R2, c[0x0][0x10]", "LDL R4, [R1]",
                  "STL [R2], R3", "LDG.E R1, [R2]", "LDS R1, [R3]", "STG.E [R0], R7", ""):
        try:
            audit("MF16", sample(extra, 32 if extra else 31))
        except ValueError:
            continue
        raise AssertionError(f"missed memory reference or instruction count error: {extra}")


def check_binary(path, cuobjdump, demangle):
    raw = subprocess.check_output([cuobjdump, "--dump-sass", path])
    listing = subprocess.check_output([demangle], input=raw).decode()
    compute = list(scan(listing))
    archs = {arch for arch, _, _ in compute}
    assert archs
    for arch in archs:
        names = {op for a, op, _ in compute if a == arch}
        assert {"F16", "F32", "F64", "I8Dot", "I32", "I16", "Narrow8", "Narrow16"} <= names
        required = {"TuringF16", "TuringI8"} if arch == "75" else {"MF16", "MBF16", "MI8"}
        assert required <= names, (arch, required - names)
    seen = {arch: [] for arch in archs}
    for section in re.split(r"(?m)^arch = sm_", listing)[1:]:
        arch = section.splitlines()[0].strip()
        for function in section.split("Function :")[1:]:
            op = re.search(r"::(write_stream|read_stream|read_cache|chase)[(<]", function.splitlines()[0])
            if not op:
                continue
            codes = [code for _, code, _ in INSTRUCTION.findall(function)]
            loads = [c for c in codes if c.startswith("LDG.")]
            stores = [c for c in codes if c.startswith("STG.")]
            assert not any(c.startswith(("LDL", "STL")) for c in codes), (arch, op[1])
            if op[1] == "read_stream":
                assert len(loads) == 4 and all(".128" in c for c in loads) and not stores, (arch, loads, stores)
            elif op[1] == "write_stream":
                assert len(stores) == 4 and all(".128" in c for c in stores) and not loads, (arch, loads, stores)
            elif op[1] == "read_cache":
                assert any(".128" in c for c in loads), (arch, loads)
            else:
                assert sum(".64" in c for c in loads) >= 32, (arch, loads)
            seen[arch].append(op[1])
    for arch, names in seen.items():
        assert sorted(names) == ["chase", "chase", "read_cache", "read_cache", "read_stream", "write_stream"], (arch, names)
    print(f"Verified {len(compute)} compute and {sum(map(len, seen.values()))} memory kernels across {len(archs)} targets")


if __name__ == "__main__":
    test_audit()
    if len(sys.argv) > 1:
        check_binary(*sys.argv[1:])
