#!/usr/bin/env python3
"""Get exact gdb backtrace of TensorRT-RTX segfault on Colab L4."""
import subprocess

cmd = (
    "gdb -batch -ex 'run' -ex 'bt 25' --args "
    "/content/venvs/runtime/bin/python /content/venvs/runtime/bin/litert-lm "
    "benchmark /content/work/phase1/tiny_int8_single_emb/model.litertlm "
    "--backend npu -p 8 -d 8 --runs 1 --max-num-tokens 64"
)
print(f"$ {cmd}", flush=True)
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
