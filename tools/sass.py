# SPDX-License-Identifier: Apache-2.0
"""Index repeated arithmetic opcodes in NVCC's compiled throughput kernels."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess


def scan(disassembly):
    for section in re.split(r"(?m)^arch = sm_", disassembly)[1:]:
        arch = section.splitlines()[0].strip()
        for function in section.split("Function :")[1:]:
            header = function.splitlines()[0]
            name = re.search(r"throughput<tb::cuda::ops::([^,]+),", header)
            if not name:
                continue
            op = re.sub(r"Narrow<(?:\(int\))?(\d+)>", r"Narrow\1", name[1])
            opcodes = Counter(re.findall(r"/\*[0-9a-f]+\*/\s+([A-Za-z][\w.]*)\s", function))
            # The loop contains 32 warp or 64 vector instructions. Ignore
            # incidental address arithmetic and register initialization.
            repeated = [code for code, count in opcodes.most_common()
                        if count >= 24 and re.match(
                            r"^(?:[A-Z]+MMA|[A-Z]+FMA|IDP|IMAD$|PRMT|I2I)", code)]
            if repeated:
                yield arch, op, " + ".join(repeated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("object")
    parser.add_argument("output")
    parser.add_argument("cuobjdump")
    parser.add_argument("demangle")
    args = parser.parse_args()
    raw = subprocess.check_output([args.cuobjdump, "--dump-sass", args.object])
    listing = subprocess.check_output([args.demangle], input=raw).decode()
    entries = list(scan(listing))
    if not entries:
        print("Warning: no SASS evidence found, reporting PTX only")
    with Path(args.output).open("w") as f:
        f.write('#include <string_view>\nnamespace tb::cuda {\n')
        f.write('const char* sass(std::string_view sm, std::string_view op) {\n')
        for arch, operation, codes in entries:
            f.write(f'  if (sm == "{arch}" && op == "{operation}") return "{codes}";\n')
        f.write('  return "";\n}\n}\n')


if __name__ == "__main__":
    main()
