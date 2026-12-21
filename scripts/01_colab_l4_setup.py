#!/usr/bin/env python3
"""Phase 0 setup & probe on Google Colab L4.

Sets up isolated virtualenvs for conversion (`convert`) and runtime (`runtime`),
probes Vulkan/WebGPU and CUDA drivers, downloads lightweight model metadata only,
and verifies live package compatibility.
"""

from __future__ import annotations

import os
import subprocess
import sys


def stream(cmd: str, check: bool = True) -> int:
  print(f"\n$ {cmd}", flush=True)
  proc = subprocess.Popen(
      cmd,
      shell=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
  )
  assert proc.stdout is not None
  for line in proc.stdout:
    print(line, end="", flush=True)
  rc = proc.wait()
  if check and rc != 0:
    raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
  return rc


def main() -> None:
  os.environ["PYTHONUNBUFFERED"] = "1"
  os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
  os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

  print("=== 1. Hardware & OS Probe ===", flush=True)
  stream("uname -srm; grep -E '^(NAME|VERSION)=' /etc/os-release", check=False)
  stream("lscpu | grep -E 'Model name|CPU\\(s\\)|AVX' | head -n 6", check=False)
  stream("free -h && df -h /content /", check=False)
  stream("nvidia-smi", check=False)
  stream(
      "ls -la /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>&1 || true",
      check=False,
  )
  stream(
      "which vulkaninfo || (apt-get update -qq && apt-get install -y -qq vulkan-tools libvulkan1)",
      check=False,
  )
  stream("vulkaninfo --summary 2>&1 | head -n 60", check=False)

  print("\n=== 2. Install uv & Create Isolated Python 3.11 Venvs ===", flush=True)
  stream(
      "which uv || (curl -LsSf https://astral.sh/uv/install.sh | sh)",
      check=True,
  )
  uv = os.path.expanduser("~/.local/bin/uv")
  if not os.path.exists(uv):
    uv = "uv"

  stream("mkdir -p /content/venvs /content/muse_meta /content/work", check=True)
  stream(f"{uv} venv --python 3.11 /content/venvs/convert", check=True)
  stream(f"{uv} venv --python 3.11 /content/venvs/runtime", check=True)

  print("\n=== 3. Install convert env (litert-torch-nightly + tf-nightly + transformers>=5.27.1) ===", flush=True)
  stream(
      f"{uv} pip install --python /content/venvs/convert/bin/python --prerelease=allow "
      "litert-torch-nightly tf-nightly 'transformers>=5.27.1' safetensors fire absl-py huggingface_hub pytest",
      check=True,
  )
  stream("/content/venvs/convert/bin/python -m pip check || true", check=False)

  print("\n=== 4. Install runtime env (litert-lm-nightly + nvidia sdk) ===", flush=True)
  stream(
      f"{uv} pip install --python /content/venvs/runtime/bin/python --prerelease=allow "
      "litert-lm-nightly ai-edge-litert-sdk-nvidia-nightly",
      check=True,
  )
  stream("/content/venvs/runtime/bin/litert-lm --version", check=False)

  print("\n=== 5. Verify imports & package versions ===", flush=True)
  verify_py = """
import importlib.metadata as md, torch, tensorflow as tf, transformers
from transformers import MuseGlimmerForConditionalGeneration
from litert_torch._convert import converter_v2
from litert_torch.generative.export_hf.model_ext import extension
print('torch:', torch.__version__, 'tf:', tf.__version__, 'v2_supported:', converter_v2.is_supported())
print('transformers:', transformers.__version__)
for p in ['litert-torch-nightly','ai-edge-litert-nightly','litert-quantizer-nightly','litert-lm-builder-nightly','litert-converter','torchao','numpy','tf-nightly']:
    try:
        print(f'  {p}=={md.version(p)}')
    except Exception:
        pass
assert converter_v2.is_supported(), 'Converter V2 must be supported!'
"""
  with open("/content/verify_env.py", "w") as f:
    f.write(verify_py)
  stream("/content/venvs/convert/bin/python /content/verify_env.py", check=True)

  print("\n=== 6. Download lightweight Muse Glimmer 1.5 metadata only ===", flush=True)
  stream(
      "/content/venvs/convert/bin/python -c \""
      "from huggingface_hub import hf_hub_download; "
      "files = ['config.json','generation_config.json','tokenizer.json','tokenizer_config.json',"
      "'chat_template.jinja','processor_config.json','model.safetensors.index.json']; "
      "[print('downloaded:', hf_hub_download('meta-models/Muse-Glimmer-1.5-30B', f, local_dir='/content/muse_meta', token=False)) for f in files]"
      "\"",
      check=True,
  )

  print("\n=== 7. Verify live MuseGlimmerTextAttention & litert-torch core/attention.py ===", flush=True)
  check_attn = """
import inspect
from litert_torch.generative.export_hf.core import attention as la
src = inspect.getsource(la)
for i, line in enumerate(src.splitlines(), 1):
    if any(k in line for k in ['is_sliding', 'layer_type', 'is_local', 'is_global']):
        print(f'{i}: {line}')
"""
  with open("/content/check_attn.py", "w") as f:
    f.write(check_attn)
  stream("/content/venvs/convert/bin/python /content/check_attn.py", check=True)

  print("\n=== SETUP COMPLETE ===", flush=True)


if __name__ == "__main__":
  main()
