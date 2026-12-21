#!/usr/bin/env python3
"""Pinpoint the exact cause of the TensorRT-RTX segfault on Colab L4."""

import os
import shutil
import subprocess


def stream(cmd: str) -> int:
  print(f"\n$ {cmd}", flush=True)
  p = subprocess.Popen(
      cmd,
      shell=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
  )
  assert p.stdout is not None
  for line in p.stdout:
    print(line, end="", flush=True)
  return p.wait()


# 1. Get exact C++ stack trace via python faulthandler / gdb if installed
stream(
    "which gdb || (apt-get update -qq && apt-get install -y -qq gdb >/dev/null 2>&1 || true)"
)
stream(
    "gdb -batch -ex 'run benchmark /content/work/phase1/tiny_int8_comp_on/model.litertlm"
    " --backend npu -p 8 -d 8 --runs 1 --max-num-tokens 64'"
    " -ex 'bt 20' --args /content/venvs/runtime/bin/python"
    " /content/venvs/runtime/bin/litert-lm 2>&1 | tail -n 60"
)

# 2. Test single_token_embedder=True with INT8 on NPU
export_single = r"""
import shutil, sys
sys.path.insert(0, "/content/repo/src")
import muse_glimmer_extension as ext_mod
from litert_torch.generative.export_hf import export as export_mod

out_d = "/content/work/phase1/tiny_int8_single_emb"
shutil.rmtree(out_d, ignore_errors=True)
export_mod.export(
    model="/content/work/phase1/tiny_ckpt_real_vocab",
    output_dir=out_d,
    task="text_generation",
    target="cpu_gpu",
    model_extension=ext_mod.MuseGlimmerExtension(),
    use_v2=True,
    delete_in_memory_params=True,
    quantization_recipe="dynamic_wi8_afp32",
    apply_gpu_composites=True,
    externalize_embedder=True,
    single_token_embedder=True,
    export_vision_encoder=False,
    prefill_lengths=[16],
    cache_length=64,
    bundle_litert_lm=True,
    keep_temporary_files=True,
    litert_lm_llm_metadata_override="none",
    use_jinja_template=False,
)
print("Exported tiny_int8_single_emb OK", flush=True)
"""
with open("/content/export_single_emb.py", "w") as f:
  f.write(export_single)

stream("/content/venvs/convert/bin/python /content/export_single_emb.py")
rc = stream(
    "/content/venvs/runtime/bin/litert-lm benchmark"
    " /content/work/phase1/tiny_int8_single_emb/model.litertlm"
    " --backend npu -p 8 -d 8 --runs 1 --max-num-tokens 64 2>&1 | tail -n 50"
)
print(f"single_token_embedder npu rc={rc}", flush=True)

# 3. Also test dynamic_wi4b32_afp32 with single_token_embedder=True + apply_gpu_composites=True
# AND test an official tiny model (or non-externalized embedder) to isolate whether it's embedder vs L4 driver
stream(
    "/content/venvs/runtime/bin/litert-lm run"
    " /content/work/phase1/tiny_int8_single_emb/model.litertlm"
    " --backend npu --no-template --max-num-tokens 64 --prompt 'Hello' 2>&1 | tail -n 40"
)
