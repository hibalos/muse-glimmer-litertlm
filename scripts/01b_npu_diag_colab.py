#!/usr/bin/env python3
"""Diagnose TensorRT-RTX (npu) on Colab L4: compare tiny INT8 vs INT4."""

import json
import os
import shutil
import subprocess


def stream(cmd: str) -> tuple[int, str]:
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
  lines = []
  for line in p.stdout:
    print(line, end="", flush=True)
    lines.append(line)
  return p.wait(), "".join(lines)


export_int8 = r"""
import os, shutil, sys
sys.path.insert(0, "/content/repo/src")
import muse_glimmer_extension as ext_mod
from litert_torch.generative.export_hf import export as export_mod

out_d = "/content/work/phase1/tiny_int8_comp_on"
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
    export_vision_encoder=False,
    prefill_lengths=[16],
    cache_length=64,
    bundle_litert_lm=True,
    keep_temporary_files=True,
    litert_lm_llm_metadata_override="none",
    use_jinja_template=False,
)
print("Exported tiny_int8_comp_on OK", flush=True)
"""
with open("/content/export_tiny_int8.py", "w") as f:
  f.write(export_int8)

results = {}
rc, _ = stream("/content/venvs/convert/bin/python /content/export_tiny_int8.py")
results["export_int8_rc"] = rc

if rc == 0:
  for backend in ["cpu", "npu"]:
    print(f"\n=== tiny_int8_comp_on backend={backend} ===", flush=True)
    rc_b, out_b = stream(
        "/content/venvs/runtime/bin/litert-lm benchmark"
        " /content/work/phase1/tiny_int8_comp_on/model.litertlm"
        f" --backend {backend} -p 8 -d 8 --runs 1 --max-num-tokens 64 --verbose"
    )
    results[f"int8_{backend}"] = {"rc": rc_b, "tail": out_b[-3000:]}
    print(f"int8 {backend} rc={rc_b}", flush=True)

print("\n=== tiny_int4_comp_on backend=npu --cache no ===", flush=True)
rc_4, out_4 = stream(
    "/content/venvs/runtime/bin/litert-lm benchmark"
    " /content/work/phase1/tiny_int4_comp_on/model.litertlm"
    " --backend npu --cache no -p 8 -d 8 --runs 1 --max-num-tokens 64"
)
results["int4_npu_nocache"] = {"rc": rc_4, "tail": out_4[-3000:]}
print(f"int4 npu nocache rc={rc_4}", flush=True)

with open("/content/work/phase1/npu_diag_colab_l4.json", "w") as f:
  json.dump(results, f, indent=2)
print("\n=== NPU DIAG DONE ===", flush=True)
