# SPDX-License-Identifier: Apache-2.0
"""CLI contract checks with GPUs hidden, suitable for build hosts."""
import json
import os
import subprocess
import sys


def run(*args):
    return subprocess.run([sys.argv[1], *args], capture_output=True, text=True,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


help_text = run("--help")
assert help_text.returncode == 0 and "--device" in help_text.stdout and "--duration" in help_text.stdout
for invalid in [("--device", "-1"), ("--device", "3x"), ("--samples", "0"),
                ("--warmup", "101"), ("--peer", "0"), ("--size-mib", "0"),
                ("--duration", "-1"), ("--duration", "abc"), ("--duration", "3601"),
                ("--suite", "cpu"), ("--numa", "2"), ("--unknown",),
                ("--peer", "1", "--suite", "compute"), ("--device",)]:
    proc = run("--json", *invalid)
    assert proc.returncode == 2, (invalid, proc)
    assert json.loads(proc.stdout)["status"] == "error"
    assert not proc.stderr
proc = run("--json")
assert proc.returncode == 1 and not proc.stderr, proc
error = json.loads(proc.stdout)
assert error["schema_version"] == 1 and error["status"] == "error" and error["error"]
assert "compute" not in error
