# SPDX-License-Identifier: Apache-2.0
"""Check the SM-specific arithmetic loops emitted by ptxas and index their opcodes."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys


INSTRUCTION = re.compile(r"/\*([0-9a-fA-F]+)\*/[ \t]+(?:@!?\w+\s+)?([A-Z][\w.]*)([^;\n]*);")
MEMORY = re.compile(r"^(?:U?LD|ST|ATOM|RED|SULD|SUST|LDGSTS|CPASYNC|TMA|CCTL|MEMBAR)")
VECTOR = {"F32": "FFMA", "F64": "DFMA", "F16": "HFMA2", "BF16": "HFMA2",
          "I32": "IMAD", "I16": "IMAD", "I8Dot": "IDP", "Narrow8": "IMAD", "Narrow16": "IMAD"}
STUB = {"EXIT", "NOP", "MOV", "LDC", "BRA", "BMOV", "UMOV", "ISETP"}


def audit(op, function):
    instructions = [(int(addr, 16), code, args) for addr, code, args in INSTRUCTION.findall(function)]
    clocks = [i for i, (_, _, args) in enumerate(instructions) if "SR_GLOBALTIMER" in args]
    if not clocks and instructions and all(code.split('.')[0] in STUB for _, code, _ in instructions):
        return None  # Unavailable target compiled to a stub.
    if len(clocks) != 2:
        raise ValueError(f"expected two global timer reads, got {len(clocks)}")
    timed = instructions[clocks[0]+1:clocks[1]]
    # Include the preheader and epilogue inside the timer bracket. A constant
    # operand such as FFMA ..., c[0][...] is a memory reference too.
    for addr, code, args in timed:
        if MEMORY.match(code) or re.search(r"\bcx?\[", args):
            raise ValueError(f"memory access at {addr:#x}: {code}{args}")
    loops = []
    for pc, code, args in timed:
        if code.split('.')[0] != "BRA":
            continue
        target = re.search(r"0x[0-9a-fA-F]+", args)
        if target and int(target[0], 16) < pc:
            loops.append((int(target[0], 16), pc))
    if len(loops) != 1:
        raise ValueError(f"expected one arithmetic loop, got {len(loops)}")
    start, end = loops[0]
    body = Counter(code for pc, code, _ in timed if start <= pc <= end)
    if op in VECTOR:
        arithmetic = [code for code in body if code.split('.')[0] == VECTOR[op]
                      and not code.startswith("IMAD.MOV")]
    else:
        arithmetic = [code for code in body if code.split('.')[0].endswith("MMA")]
    count = sum(body[code] for code in arithmetic)
    expected = 64 if op in VECTOR else 32
    if count != expected:
        raise ValueError(f"expected {expected} arithmetic instructions, got {count} ({dict(body)})")
    if op.startswith("Narrow"):
        conversions = [code for code in body if code.startswith(("PRMT", "I2I"))]
        if sum(body[code] for code in conversions) != expected:
            raise ValueError("missing per-step accumulator truncation")
        arithmetic.extend(conversions)
    result = " + ".join(arithmetic)
    # Scheduling padding can be intentional. Flag unusually long loops for
    # review without claiming a hardware limit or rejecting valid code.
    extra = sum(body.values()) - sum(body[code] for code in arithmetic)
    if extra > expected // 2:
        result += f" ({extra} extra instructions per loop)"
    return result


def scan(disassembly):
    for section in re.split(r"(?m)^arch = sm_", disassembly)[1:]:
        arch = section.splitlines()[0].strip()
        for function in section.split("Function :")[1:]:
            name = re.search(r"throughput<tb::cuda::ops::([^,]+),", function.splitlines()[0])
            if not name:
                continue
            op = re.sub(r"Narrow<(?:\(int\))?(\d+)>", r"Narrow\1", name[1])
            try:
                codes = audit(op, function)
            except ValueError as err:
                raise ValueError(f"sm_{arch} {op}: {err}") from err
            if codes:
                yield arch, op, codes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("object")
    parser.add_argument("output")
    parser.add_argument("cuobjdump")
    parser.add_argument("demangle")
    args = parser.parse_args()
    raw = subprocess.check_output([args.cuobjdump, "--dump-sass", args.object])
    listing = subprocess.check_output([args.demangle], input=raw).decode()
    try:
        entries = list(scan(listing))
    except ValueError as err:
        parser.error(str(err))
    if not entries:
        parser.error("no timed machine code found in the CUDA object")
    for arch, op, codes in entries:
        if "extra instructions" in codes:
            print(f"Review sm_{arch} {op}: {codes}", file=sys.stderr)
    print(f"Checked {len(entries)} register-only loops in {len(set(a for a, _, _ in entries))} SM targets")
    with Path(args.output).open("w") as f:
        f.write('#include <string_view>\nnamespace tb::cuda {\n')
        f.write('const char* sass(std::string_view sm, std::string_view op) {\n')
        for arch, operation, codes in entries:
            f.write(f'  if (sm == "{arch}" && op == "{operation}") return "{codes}";\n')
        f.write('  return "";\n}\n}\n')


if __name__ == "__main__":
    main()
