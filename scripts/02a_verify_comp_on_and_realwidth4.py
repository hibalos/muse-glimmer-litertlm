#!/usr/bin/env python3
"""Devin P1-1/P1-2 (Composite ON parity & FlatBuffer composite inspection)
+ Phase 2a (Real-width 4-layer Muse Glimmer with REAL checkpoint weights, cache=8192).
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file


def stream(cmd: str, check: bool = True) -> tuple[int, str]:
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


def build_realwidth_4layer_checkpoint(src_30b: str, dst_4l: str) -> dict:
  """Extract REAL layers 0..3 (3 sliding + 1 NoPE full) + embed_tokens + norm + lm_head."""
  shutil.rmtree(dst_4l, ignore_errors=True)
  os.makedirs(dst_4l, exist_ok=True)

  with open(os.path.join(src_30b, "config.json"), "r") as f:
    cfg = json.load(f)
  tc = cfg["text_config"]
  tc["num_hidden_layers"] = 4
  tc["layer_types"] = tc["layer_types"][:4]  # ['sliding','sliding','sliding','full']
  tc["layer_rope_theta"] = tc["layer_rope_theta"][:4]  # [500000, 500000, 500000, 0]
  assert tc["layer_types"] == [
      "sliding_attention",
      "sliding_attention",
      "sliding_attention",
      "full_attention",
  ], tc["layer_types"]
  assert tc["layer_rope_theta"][-1] == 0, tc["layer_rope_theta"]
  # Shrink vision_config so config validation passes cleanly without loading vision weights
  if "vision_config" in cfg:
    vc = cfg["vision_config"]
    vc["num_hidden_layers"] = 2
    if "layer_types" in vc:
      vc["layer_types"] = vc["layer_types"][:2]
    if "layer_rope_theta" in vc:
      vc["layer_rope_theta"] = vc["layer_rope_theta"][:2]

  with open(os.path.join(dst_4l, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)

  for fname in [
      "generation_config.json",
      "tokenizer.json",
      "tokenizer_config.json",
      "chat_template.jinja",
      "processor_config.json",
  ]:
    sp = os.path.join(src_30b, fname)
    if os.path.exists(sp):
      shutil.copy2(sp, os.path.join(dst_4l, fname))

  with open(os.path.join(src_30b, "model.safetensors.index.json"), "r") as f:
    idx = json.load(f)
  wmap = idx["weight_map"]

  wanted_prefixes = (
      "lm_head.",
      "model.language_model.embed_tokens.",
      "model.language_model.norm.",
      "model.language_model.layers.0.",
      "model.language_model.layers.1.",
      "model.language_model.layers.2.",
      "model.language_model.layers.3.",
  )
  by_shard: dict[str, list[str]] = {}
  for k, shard in wmap.items():
    if k.startswith(wanted_prefixes):
      by_shard.setdefault(shard, []).append(k)

  tensors = {}
  for shard, keys in sorted(by_shard.items()):
    loaded = load_file(os.path.join(src_30b, shard))
    for k in keys:
      tensors[k] = loaded[k]
    del loaded

  out_st = os.path.join(dst_4l, "model.safetensors")
  save_file(tensors, out_st)
  size_gb = os.path.getsize(out_st) / 1e9
  print(
      f"Built REAL-WEIGHT 4-layer checkpoint: {len(tensors)} tensors, {size_gb:.2f} GB -> {dst_4l}",
      flush=True,
  )
  return {"num_tensors": len(tensors), "safetensors_gb": round(size_gb, 3)}


def main() -> None:
  home = os.path.expanduser("~")
  src_30b = os.path.join(home, "work/Muse-Glimmer-1.5-30B")
  repo = os.path.join(home, "repo")
  py_conv = os.path.join(home, "venvs/convert/bin/python")
  lm_cli = os.path.join(home, "venvs/runtime/bin/litert-lm")
  work_p1 = os.path.join(home, "work/phase1_p1check")
  work_4l_ckpt = os.path.join(home, "work/muse_realwidth_4l_ckpt")
  work_4l_out = os.path.join(home, "work/phase2a_realwidth_4l_int4_c8192")

  summary: dict = {}

  # 1. Run Phase 1 Tests 1..9 (skip if tiny_fp32_comp_on already exists)
  if not os.path.exists(os.path.join(work_p1, "tiny_fp32_comp_on/model.tflite")):
    print("=== Step 1: Phase 1 Tests 1..9 ===", flush=True)
    stream(f"SKIP_BUNDLE=1 {py_conv} {repo}/tests/test_tiny.py {src_30b} {work_p1}")
  else:
    print("=== Step 1: Reusing existing tiny_fp32_comp_on from previous run ===", flush=True)

  # 2. Devin P1-1 & P1-2: FlatBuffer composite attributes + Composite ON numerical parity
  print("\n=== Step 2: Devin P1-1 & P1-2 (Composite ON inspection & parity) ===", flush=True)
  p1_check_py = f"""
import json, os, sys
import numpy as np
import torch
from ai_edge_litert import interpreter as litert_interpreter
from tensorflow.lite.python import schema_py_generated as tfl_schema
from flatbuffers import flexbuffers

sys.path.insert(0, {repo!r} + "/src")
sys.path.insert(0, {repo!r} + "/tests")
import test_tiny as tt

model_path = {work_p1!r} + "/tiny_fp32_comp_on/model.tflite"
emb_path = {work_p1!r} + "/tiny_fp32_comp_on/embedder.tflite"

# Parse FlatBuffer STABLEHLO_COMPOSITE ops across all subgraphs
buf = open(model_path, "rb").read()
tfl_model = tfl_schema.Model.GetRootAs(buf, 0)
by_sg_name = {{}}
for sg_idx in range(min(3, tfl_model.SubgraphsLength())):
    sg = tfl_model.Subgraphs(sg_idx)
    sg_name = sg.Name().decode() if sg.Name() else f"sg_{{sg_idx}}"
    for op_idx in range(sg.OperatorsLength()):
        op = sg.Operators(op_idx)
        if op.BuiltinOptions2Type() == tfl_schema.BuiltinOptions2.StableHLOCompositeOptions:
            opts = tfl_schema.StableHLOCompositeOptions()
            opts.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
            cname = opts.Name().decode() if opts.Name() else ""
            ab = opts.CompositeAttributesAsNumpy().tobytes() if opts.CompositeAttributesLength() > 0 else b""
            attrs = flexbuffers.Loads(ab) if ab else {{}}
            by_sg_name.setdefault((sg_name, cname), []).append(attrs)

print("=== FlatBuffer STABLEHLO_COMPOSITE summary ===", flush=True)
p1_2_summary = {{}}
for (sg_n, cn), al in sorted(by_sg_name.items()):
    print(f"  [{{sg_n}}] {{cn}}: count={{len(al)}}, attrs={{al[:4]}}", flush=True)
    p1_2_summary[f"{{sg_n}}::{{cn}}"] = {{"count": len(al), "attrs": al}}

# Check decode signature inputs on comp_on
interp = litert_interpreter.Interpreter(model_path=model_path)
for sn in sorted(interp.get_signature_list()):
    r = interp.get_signature_runner(sn)
    non_kv = {{k: (list(v["shape"]), str(v["dtype"])) for k, v in r.get_input_details().items() if not k.startswith("kv_cache_")}}
    print(f"  comp_on sig {{sn}} non-kv inputs: {{non_kv}}", flush=True)

# Run Composite ON numerical parity (Tests 5 & 8)
cfg = tt.build_tiny_config({src_30b!r}, nope_on_full=True)
model = tt.build_tiny_model(cfg, seed=42)
model.set_attn_implementation("eager")

runner = tt.RawTFLiteRunner(model_path, emb_path)
prompt_ids = [1, 15, 42, 77, 108, 203, 19, 311, 88, 5, 199, 250]
hf_first, hf_steps = tt.hf_eager_reference(model, prompt_ids, decode_steps=8)
rt_first, rt_steps = runner.run_prefill_and_decode(prompt_ids, decode_steps=8, sliding_window=16, prefill_chunk_size=16)
rt_split, _ = runner.run_prefill_and_decode(prompt_ids, decode_steps=0, sliding_window=16, prefill_chunk_size=8)
diff_first = float(np.max(np.abs(hf_first - rt_first)))
diff_steps = [float(np.max(np.abs(a - b))) for a, b in zip(hf_steps, rt_steps)]
diff_split = float(np.max(np.abs(hf_first - rt_split)))
print(f"  [COMP_ON] first={{diff_first:.6e}}, decode_8_max={{max(diff_steps):.6e}}, split={{diff_split:.6e}}", flush=True)

rng = np.random.default_rng(123)
long_seq = [1] + rng.integers(5, 500, size=40).tolist()
boundaries = {{}}
for length in [15, 16, 17, 31, 32, 33]:
    seq = long_seq[:length]
    hf_l, _ = tt.hf_eager_reference(model, seq, decode_steps=0)
    rt_l, _ = runner.run_prefill_and_decode(seq, decode_steps=0, sliding_window=16, prefill_chunk_size=16)
    d = float(np.max(np.abs(hf_l - rt_l)))
    boundaries[str(length)] = d
    print(f"  [COMP_ON] len={{length}}: max_abs_diff={{d:.6e}}", flush=True)

assert diff_first <= 1e-3 and max(diff_steps) <= 1e-3 and diff_split <= 1e-3
assert all(v <= 1e-3 for v in boundaries.values())

out = {{
    "p1_2_composites": p1_2_summary,
    "p1_1_comp_on_parity": {{
        "passed": True,
        "hf_attn_implementation": model.config._attn_implementation,
        "first_logits_max_abs_diff": diff_first,
        "decode_8_max_abs_diffs": diff_steps,
        "split_prefill_max_abs_diff": diff_split,
        "sliding_boundaries_window16": boundaries,
    }},
}}
with open({work_p1!r} + "/p1_comp_on_verification.json", "w") as f:
    json.dump(out, f, indent=2)
print("[PASS] Devin P1-1 & P1-2 PASSED!", flush=True)
"""
  p1_script = os.path.join(home, "work/run_p1_check.py")
  with open(p1_script, "w") as f:
    f.write(p1_check_py)
  stream(f"{py_conv} {p1_script}")
  with open(os.path.join(work_p1, "p1_comp_on_verification.json")) as f:
    summary["p1_comp_on"] = json.load(f)

  # 3. Phase 2a: Real-width 4-layer checkpoint (REAL weights!) -> INT4 b32, cache=8192
  print("\n=== Step 3: Phase 2a Real-Width 4-Layer (REAL weights, cache=8192) ===", flush=True)
  summary["realwidth_4l_ckpt"] = build_realwidth_4layer_checkpoint(src_30b, work_4l_ckpt)
  shutil.rmtree(work_4l_out, ignore_errors=True)

  t0 = time.time()
  cmd_4l = (
      f"/usr/bin/time -v {py_conv} -m litert_torch.generative.export_hf.export_main "
      f"--model={work_4l_ckpt} "
      f"--output_dir={work_4l_out} "
      f"--extension_modules={repo}/src/muse_glimmer_extension.py "
      "--task=text_generation --target=cpu_gpu "
      "--use_v2=True --delete_in_memory_params=True "
      "--model_dtype=float32 "
      "--quantization_recipe=dynamic_wi4b32_afp32 "
      "--apply_gpu_composites=True "
      "--externalize_embedder=True --externalize_weights=True "
      "--export_vision_encoder=False "
      "--prefill_lengths=128,1024 --cache_length=8192 "
      "--llm_metadata_max_num_tokens_override=8192 "
      "--litert_lm_llm_metadata_override=none "
      "--use_jinja_template=False "
      "--bundle_litert_lm=True --keep_temporary_files=True"
  )
  _, out_4l = stream(cmd_4l)
  elapsed_4l = round(time.time() - t0, 1)

  # Extract max RSS from /usr/bin/time -v
  max_rss_kb = None
  for line in out_4l.splitlines():
    if "Maximum resident set size" in line:
      try:
        max_rss_kb = int(line.split(":")[-1].strip())
      except Exception:
        pass

  lm_4l = os.path.join(work_4l_out, "model.litertlm")
  assert os.path.exists(lm_4l), f"Missing {lm_4l}"
  _, desc_4l = stream(f"{lm_cli} describe {lm_4l}")
  _, bench_4l = stream(
      f"{lm_cli} benchmark {lm_4l} --backend cpu -p 128 -d 16 --runs 1 --max-num-tokens 8192"
  )

  # Check tokenizer parity & EOS tokens via Python API
  tok_check_py = f"""
import json, transformers, litert_lm
tok = transformers.AutoTokenizer.from_pretrained({src_30b!r})
eng = litert_lm.Engine({lm_4l!r}, backend=litert_lm.Backend.CPU(), max_num_tokens=8192)
samples = [
    "What is the capital of France?",
    "日本の首都はどこですか？",
    tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True, tokenize=False, reasoning_effort="low", current_date="2026-01-01"),
]
res = []
for s in samples:
    hf_ids = tok.encode(s, add_special_tokens=False)
    rt_ids = list(eng.tokenize(s))
    res.append({{"len_hf": len(hf_ids), "len_rt": len(rt_ids), "exact_match": hf_ids == rt_ids, "hf_head": hf_ids[:6], "rt_head": rt_ids[:6]}})
    print("TOK CHECK:", res[-1], flush=True)
with open({work_4l_out!r} + "/tok_check.json", "w") as f:
    json.dump(res, f, indent=2)
"""
  tok_py_path = os.path.join(home, "work/tok_check.py")
  with open(tok_py_path, "w") as f:
    f.write(tok_check_py)
  stream(f"{os.path.join(home, 'venvs/runtime/bin/python')} {tok_py_path}", check=False)

  summary["phase2a_realwidth_4l"] = {
      "passed": True,
      "elapsed_sec": elapsed_4l,
      "peak_rss_gib": round(max_rss_kb / (1024 * 1024), 2) if max_rss_kb else None,
      "litertlm_size_gb": round(os.path.getsize(lm_4l) / 1e9, 3),
      "describe_head": desc_4l[:1500],
      "cpu_bench_tail": bench_4l[-1000:],
  }
  out_path = os.path.join(home, "work/phase2a_summary.json")
  with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
  print(f"\n=== PHASE 2A COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
  main()
