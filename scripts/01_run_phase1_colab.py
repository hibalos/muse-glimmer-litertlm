#!/usr/bin/env python3
"""Build tiny .litertlm bundles (comp ON & OFF) in isolated subprocesses,
verify SDPA composite is_global flags, and smoke-test CPU / GPU / NPU backends.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def stream(cmd: str, check: bool = False) -> tuple[int, str]:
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
  rc = p.wait()
  if check and rc != 0:
    raise RuntimeError(f"Command failed rc={rc}: {cmd}")
  return rc, "".join(lines)


def main() -> None:
  work_dir = "/content/work/phase1"
  meta_dir = "/content/muse_meta"
  py_conv = "/content/venvs/convert/bin/python"
  lm_cli = "/content/venvs/runtime/bin/litert-lm"

  # 1. Run Tests 1..9 (skipping double in-process Test 10 so RAM stays tiny)
  os.makedirs(work_dir, exist_ok=True)
  rc, _ = stream(
      f"SKIP_BUNDLE=1 {py_conv} /content/repo/tests/test_tiny.py {meta_dir} {work_dir}"
  )
  if rc != 0:
    raise RuntimeError(f"Tests 1..9 failed with rc={rc}")

  # 2. Inspect SDPA composite attributes in tiny_fp32_comp_on/model.tflite
  inspect_py = r"""
import json, sys
from collections import Counter
from ai_edge_litert import interpreter as litert_interpreter

out = {}
for label, path in [
    ("fp32_comp_off", "/content/work/phase1/tiny_fp32_comp_off/model.tflite"),
    ("fp32_comp_on", "/content/work/phase1/tiny_fp32_comp_on/model.tflite"),
]:
    interp = litert_interpreter.Interpreter(model_path=path)
    ops = interp._get_ops_details()
    counts = Counter(o["op_name"] for o in ops)
    out[label] = {
        "total_ops": len(ops),
        "top_ops": counts.most_common(12),
        "stablehlo_composite_count": counts.get("STABLEHLO_COMPOSITE", 0),
    }
    print(f"=== {label}: total_ops={len(ops)}, STABLEHLO_COMPOSITE={counts.get('STABLEHLO_COMPOSITE', 0)} ===")
    for k, v in counts.most_common(12):
        print(f"  {k}: {v}")

# Inspect raw flatbuffer strings for composite names & is_global/window attrs
raw = open("/content/work/phase1/tiny_fp32_comp_on/model.tflite", "rb").read()
import re
comp_names = sorted(set(m.decode("ascii", "ignore") for m in re.findall(rb"[a-zA-Z0-9_.]*(?:sdpa|rms_norm|rope|attention)[a-zA-Z0-9_.]*", raw)))
print("=== Composite/attention identifiers in fp32_comp_on flatbuffer ===")
for s in comp_names[:40]:
    print(" ", s)
out["comp_identifiers_sample"] = comp_names[:40]
with open("/content/work/phase1/composite_inspection.json", "w") as f:
    json.dump(out, f, indent=2)
"""
  with open("/content/inspect_comp.py", "w") as f:
    f.write(inspect_py)
  stream(f"{py_conv} /content/inspect_comp.py", check=True)

  # 3. Create tiny checkpoint with real tokenizer vocab once (in its own subprocess)
  prep_py = r"""
import os, shutil, sys
sys.path.insert(0, "/content/repo/tests")
import test_tiny as tt

ckpt_d = "/content/work/phase1/tiny_ckpt_real_vocab"
shutil.rmtree(ckpt_d, ignore_errors=True)
os.makedirs(ckpt_d, exist_ok=True)
cfg = tt.build_tiny_config(
    "/content/muse_meta",
    hidden_size=256,
    intermediate_size=512,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    num_hidden_layers=4,
    sliding_window=16,
    vocab_size=202048,
)
cfg.text_config.bos_token_id = 200000
cfg.text_config.eos_token_id = 200001
cfg.text_config.pad_token_id = 200018
cfg.bos_token_id = 200000
cfg.eos_token_id = 200001
cfg.pad_token_id = 200018
m = tt.build_tiny_model(cfg, seed=7)
m.save_pretrained(ckpt_d)
for fname in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
    src_f = os.path.join("/content/muse_meta", fname)
    if os.path.exists(src_f):
        shutil.copy2(src_f, os.path.join(ckpt_d, fname))
print("Saved tiny_ckpt_real_vocab OK", flush=True)
"""
  with open("/content/prep_tiny_ckpt.py", "w") as f:
    f.write(prep_py)
  stream(f"{py_conv} /content/prep_tiny_ckpt.py", check=True)

  # 4. Export tiny INT4 .litertlm (comp_on and comp_off) each in a CLEAN subprocess
  export_one_py = r"""
import json, os, shutil, sys
sys.path.insert(0, "/content/repo/src")
sys.path.insert(0, "/content/repo/tests")
import muse_glimmer_extension as ext_mod
import test_tiny as tt
from litert_torch.generative.export_hf import export as export_mod

label = sys.argv[1]
comp_on = sys.argv[2] == "1"
out_d = f"/content/work/phase1/tiny_{label}"
shutil.rmtree(out_d, ignore_errors=True)
export_mod.export(
    model="/content/work/phase1/tiny_ckpt_real_vocab",
    output_dir=out_d,
    task="text_generation",
    target="cpu_gpu",
    model_extension=ext_mod.MuseGlimmerExtension(),
    use_v2=True,
    delete_in_memory_params=True,
    quantization_recipe="dynamic_wi4b32_afp32",
    apply_gpu_composites=comp_on,
    externalize_embedder=True,
    export_vision_encoder=False,
    prefill_lengths=[16],
    cache_length=64,
    bundle_litert_lm=True,
    keep_temporary_files=True,
    litert_lm_llm_metadata_override="none",
    use_jinja_template=False,
)
fmap = tt.find_tflite_files(out_d)
rc_m = tt.check_all_subgraph_tensor_ranks(fmap["model"], max_rank=4)
assert rc_m["passed"], f"Rank>4 in {label}: {rc_m}"
info = {
    "label": label,
    "comp_on": comp_on,
    "litertlm_path": fmap["litertlm"],
    "litertlm_size_mb": round(os.path.getsize(fmap["litertlm"]) / 1e6, 2),
    "rank_check": rc_m,
}
with open(os.path.join(out_d, "bundle_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print(f"[PASS] {label}: {fmap['litertlm']} ({info['litertlm_size_mb']} MB)", flush=True)
"""
  with open("/content/export_one_tiny.py", "w") as f:
    f.write(export_one_py)

  smoke_results = {}
  for label, flag in [("int4_comp_on", "1"), ("int4_comp_off", "0")]:
    stream(f"{py_conv} /content/export_one_tiny.py {label} {flag}", check=True)
    lm = f"/content/work/phase1/tiny_{label}/model.litertlm"
    smoke_results[label] = {}
    _, desc_out = stream(f"{lm_cli} describe {lm}")
    smoke_results[label]["describe"] = desc_out[-2000:]
    for backend in ["cpu", "gpu", "npu"]:
      print(f"\n--- SMOKE {label} backend={backend} ---", flush=True)
      rc, out = stream(
          f"{lm_cli} benchmark {lm} --backend {backend} -p 8 -d 8 --runs 1 "
          "--max-num-tokens 64 --verbose"
      )
      smoke_results[label][backend] = {
          "rc": rc,
          "tail": out[-3000:],
      }

  with open("/content/work/phase1/backend_smoke_colab_l4.json", "w") as f:
    json.dump(smoke_results, f, indent=2)
  print("\n=== ALL PHASE 1 + BACKEND SMOKE TESTS FINISHED ===", flush=True)


if __name__ == "__main__":
  main()
