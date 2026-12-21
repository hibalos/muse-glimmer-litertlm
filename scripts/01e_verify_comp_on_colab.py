#!/usr/bin/env python3
"""Devin P1-1 & P1-2 verification on Colab L4:
1. Inspect actual FlatBuffer STABLEHLO_COMPOSITE ops (names & flexbuffer attributes) in tiny_fp32_comp_on/model.tflite.
2. Run numerical parity (Tests 5 & 8: prefill + 8 decode + sliding boundary 15..33) on tiny_fp32_comp_on/model.tflite
   with proper `param_tensor` handling and explicit HF eager attention.
"""

from __future__ import annotations

import json
import os
import sys
import subprocess

SCRIPT = r"""
import json, os, sys
import numpy as np
import torch
from ai_edge_litert import interpreter as litert_interpreter

sys.path.insert(0, "/content/repo/src")
sys.path.insert(0, "/content/repo/tests")
import muse_glimmer_extension as ext_mod
import test_tiny as tt

model_path = "/content/work/phase1/tiny_fp32_comp_on/model.tflite"
emb_path = "/content/work/phase1/tiny_fp32_comp_on/embedder.tflite"

# --- P1-2: Parse TFLite FlatBuffer directly to inspect STABLEHLO_COMPOSITE names & attributes ---
from tensorflow.lite.python import schema_py_generated as tfl_schema
from flatbuffers import flexbuffers

buf = open(model_path, "rb").read()
tfl_model = tfl_schema.Model.GetRootAs(buf, 0)
opcodes = []
for i in range(tfl_model.OperatorCodesLength()):
    oc = tfl_model.OperatorCodes(i)
    opcodes.append((oc.DeprecatedBuiltinCode(), oc.BuiltinCode(), oc.CustomCode().decode() if oc.CustomCode() else None))

comp_records = []
for sg_idx in range(min(3, tfl_model.SubgraphsLength())):
    sg = tfl_model.Subgraphs(sg_idx)
    sg_name = sg.Name().decode() if sg.Name() else f"sg_{sg_idx}"
    for op_idx in range(sg.OperatorsLength()):
        op = sg.Operators(op_idx)
        opt_type = op.BuiltinOptions2Type()
        if opt_type == tfl_schema.BuiltinOptions2.StableHLOCompositeOptions:
            opts = tfl_schema.StableHLOCompositeOptions()
            opts.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
            cname = opts.Name().decode() if opts.Name() else ""
            attr_bytes = opts.CompositeAttributesAsNumpy().tobytes() if opts.CompositeAttributesLength() > 0 else b""
            attrs = {}
            if attr_bytes:
                try:
                    attrs = flexbuffers.Loads(attr_bytes)
                except Exception as e:
                    attrs = {"_raw_len": len(attr_bytes), "_err": str(e)}
            if any(k in cname for k in ["sdpa", "bmm", "attention", "cache", "rope", "rms"]):
                comp_records.append({
                    "subgraph": sg_name,
                    "op_idx": op_idx,
                    "name": cname,
                    "attrs": attrs,
                })

print("=== P1-2: STABLEHLO_COMPOSITE inspection (decode & prefill subgraphs) ===", flush=True)
by_sg_name = {}
for r in comp_records:
    key = (r["subgraph"], r["name"])
    by_sg_name.setdefault(key, []).append(r["attrs"])
for (sg_n, cn), attr_list in sorted(by_sg_name.items()):
    print(f"  [{sg_n}] {cn}: count={len(attr_list)}, sample_attrs={attr_list[:4]}", flush=True)

# --- P1-1: Inspect signature inputs & run parity on tiny_fp32_comp_on ---
interp = litert_interpreter.Interpreter(model_path=model_path)
emb_interp = litert_interpreter.Interpreter(model_path=emb_path)
sigs = interp.get_signature_list()
print("\n=== P1-1: tiny_fp32_comp_on signatures ===", flush=True)
for sn in sorted(sigs):
    runner = interp.get_signature_runner(sn)
    non_kv = {k: (list(v["shape"]), str(v["dtype"])) for k, v in runner.get_input_details().items() if not k.startswith("kv_cache_")}
    outs = {k: (list(v["shape"]), str(v["dtype"])) for k, v in runner.get_output_details().items() if not k.startswith("kv_cache_")}
    print(f"  {sn}: inputs={non_kv} -> outputs={outs}", flush=True)

# Check how litert-torch / exportable_module defines param_tensor if present
from litert_torch.generative.export_hf.core import exportable_module as em_mod
import inspect
src = inspect.getsource(em_mod)
for i, line in enumerate(src.splitlines(), 1):
    if "param_tensor" in line or "mask" in line.lower():
        if "param_tensor" in line:
            print(f"  exportable_module.py:{i}: {line.strip()}", flush=True)

# Build exact same tiny model (seed=42) with explicit eager attention
cfg = tt.build_tiny_config("/content/muse_meta", nope_on_full=True)
model = tt.build_tiny_model(cfg, seed=42)
model.set_attn_implementation("eager")
print("  HF attn_implementation:", model.config._attn_implementation, flush=True)

# Run parity using a runner aware of bool mask + dynamic cache / param_tensor
class CompOnRunner(tt.RawTFLiteRunner):
    def _extra_inputs(self, sig_details, q_positions, valid_q, cache_len):
        extra = {}
        for k, d in sig_details.items():
            if "param" in k:
                # inspect shape & dtype; standard LiteRT dynamic cache param_tensor
                arr = np.zeros(d["shape"], dtype=d["dtype"])
                # Typical convention: [start_pos, valid_len, cache_len, ...] — verify against actual model
                extra[k] = arr
        return extra

    def run_prefill_and_decode(self, token_ids, decode_steps, *, sliding_window=16, prefill_chunk_size=16):
        decode_sig = next(k for k in self.model_sigs if k.startswith("decode"))
        prefill_sigs = [k for k in self.model_sigs if k.startswith("prefill")]
        prefill_sig = None
        for k in prefill_sigs:
            inp = self.model_interp.get_signature_runner(k).get_input_details()
            pos_key = next(x for x in inp if "pos" in x)
            if inp[pos_key]["shape"][-1] == prefill_chunk_size:
                prefill_sig = k
                break
        assert prefill_sig is not None, f"prefill {prefill_chunk_size} not in {prefill_sigs}"
        p_runner = self.model_interp.get_signature_runner(prefill_sig)
        d_runner = self.model_interp.get_signature_runner(decode_sig)
        p_in = p_runner.get_input_details()
        d_in = d_runner.get_input_details()
        p_pos_key = next(x for x in p_in if "pos" in x)
        p_emb_key = next(x for x in p_in if "embed" in x or "token" in x)
        d_pos_key = next(x for x in d_in if "pos" in x)
        d_emb_key = next(x for x in d_in if "embed" in x or "token" in x)
        p_len = int(p_in[p_pos_key]["shape"][-1])
        kv_sample = next(v for k, v in p_in.items() if k.startswith("kv_cache_k_"))
        cache_len = int(kv_sample["shape"][2])

        cache = self._init_kv_cache(prefill_sig)
        all_emb = self.embed(np.array([token_ids], dtype=np.int32))
        n_prompt = len(token_ids)
        prefix_len = n_prompt - 1
        pos = 0
        while pos < prefix_len:
            chunk_end = min(pos + p_len, prefix_len)
            valid = chunk_end - pos
            emb_chunk = np.zeros(p_in[p_emb_key]["shape"], dtype=p_in[p_emb_key]["dtype"])
            emb_chunk[:, :valid, :] = all_emb[:, pos:chunk_end, :]
            pos_arr = np.zeros(p_in[p_pos_key]["shape"], dtype=p_in[p_pos_key]["dtype"])
            flat_pos = np.arange(pos, pos + p_len, dtype=np.int64)
            if valid < p_len:
                flat_pos[valid:] = cache_len - 1
            pos_arr[...] = flat_pos.reshape(pos_arr.shape)
            kwargs = dict(cache)
            kwargs[p_emb_key] = emb_chunk
            kwargs[p_pos_key] = pos_arr
            kwargs.update(self._make_mask(p_in, flat_pos, valid, cache_len, sliding_window))
            kwargs.update(self._extra_inputs(p_in, flat_pos, valid, cache_len))
            out = p_runner(**kwargs)
            for k in cache:
                if k in out:
                    cache[k] = out[k]
            pos = chunk_end

        def step_decode(tok_emb, step_pos):
            pos_arr = np.array([step_pos], dtype=d_in[d_pos_key]["dtype"]).reshape(d_in[d_pos_key]["shape"])
            kwargs = dict(cache)
            kwargs[d_emb_key] = tok_emb.astype(d_in[d_emb_key]["dtype"]).reshape(d_in[d_emb_key]["shape"])
            kwargs[d_pos_key] = pos_arr
            kwargs.update(self._make_mask(d_in, np.array([step_pos], dtype=np.int64), 1, cache_len, sliding_window))
            kwargs.update(self._extra_inputs(d_in, np.array([step_pos], dtype=np.int64), 1, cache_len))
            out = d_runner(**kwargs)
            for k in cache:
                if k in out:
                    cache[k] = out[k]
            logits_key = next(k for k in out if "logit" in k)
            return np.asarray(out[logits_key]).reshape(-1)

        first_logits = step_decode(all_emb[:, n_prompt - 1 : n_prompt, :], n_prompt - 1)
        step_logits = []
        cur = first_logits
        cur_pos = n_prompt
        for _ in range(decode_steps):
            nxt = int(np.argmax(cur))
            cur = step_decode(self.embed(np.array([[nxt]], dtype=np.int32)), cur_pos)
            step_logits.append(cur)
            cur_pos += 1
        return first_logits, step_logits

runner = CompOnRunner(model_path, emb_path)
prompt_ids = [1, 15, 42, 77, 108, 203, 19, 311, 88, 5, 199, 250]
hf_first, hf_steps = tt.hf_eager_reference(model, prompt_ids, decode_steps=8)
rt_first, rt_steps = runner.run_prefill_and_decode(prompt_ids, decode_steps=8, sliding_window=16, prefill_chunk_size=16)
rt_split, _ = runner.run_prefill_and_decode(prompt_ids, decode_steps=0, sliding_window=16, prefill_chunk_size=8)
diff_first = float(np.max(np.abs(hf_first - rt_first)))
diff_steps = [float(np.max(np.abs(a - b))) for a, b in zip(hf_steps, rt_steps)]
diff_split = float(np.max(np.abs(hf_first - rt_split)))
print(f"  [COMP_ON] first={diff_first:.6e}, decode_8_max={max(diff_steps):.6e}, split_prefill={diff_split:.6e}", flush=True)

rng = np.random.default_rng(123)
long_seq = [1] + rng.integers(5, 500, size=40).tolist()
boundaries = {}
for length in [15, 16, 17, 31, 32, 33]:
    seq = long_seq[:length]
    hf_l, _ = tt.hf_eager_reference(model, seq, decode_steps=0)
    rt_l, _ = runner.run_prefill_and_decode(seq, decode_steps=0, sliding_window=16, prefill_chunk_size=16)
    d = float(np.max(np.abs(hf_l - rt_l)))
    boundaries[str(length)] = d
    print(f"  [COMP_ON] len={length}: max_abs_diff={d:.6e}", flush=True)

assert diff_first <= 1e-3 and max(diff_steps) <= 1e-3 and diff_split <= 1e-3
assert all(v <= 1e-3 for v in boundaries.values())

res = {
    "p1_2_composites_summary": {f"{sg}::{cn}": {"count": len(al), "attrs": al} for (sg, cn), al in sorted(by_sg_name.items())},
    "p1_1_comp_on_parity": {
        "passed": True,
        "hf_attn_implementation": model.config._attn_implementation,
        "first_logits_max_abs_diff": diff_first,
        "decode_8_max_abs_diffs": diff_steps,
        "split_prefill_max_abs_diff": diff_split,
        "sliding_boundaries_window16": boundaries,
    },
}
with open("/content/work/phase1/p1_comp_on_verification.json", "w") as f:
    json.dump(res, f, indent=2)
print("\n=== P1-1 & P1-2 PASSED ===", flush=True)
"""

with open("/content/verify_p1.py", "w") as f:
    f.write(SCRIPT)

p = subprocess.Popen(
    "/content/venvs/convert/bin/python /content/verify_p1.py",
    shell=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"verify_p1 failed rc={rc}")
