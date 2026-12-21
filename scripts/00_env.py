#!/usr/bin/env python3
"""Collect anonymized environment metadata (OS, CPU, RAM, GPU, tool versions).

Deliberately omits hostnames, usernames, home paths, and cloud project IDs so
outputs can be safely committed to a public repository.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def _run(cmd: str, timeout: int = 30) -> str:
  try:
    p = subprocess.run(
        cmd,
        shell=True,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    return out if out else err
  except Exception as exc:
    return f"<error: {exc}>"


def _pkg_version(name: str) -> str | None:
  try:
    import importlib.metadata as md

    return md.version(name)
  except Exception:
    return None


def collect() -> dict:
  info: dict = {
      "collected_at_utc": datetime.now(timezone.utc).isoformat(),
      "os": {
          "system": platform.system(),
          "release": platform.release(),
          "machine": platform.machine(),
      },
      "python": platform.python_version(),
      "packages": {},
      "cli_tools": {},
  }

  if platform.system() == "Linux":
    info["os"]["distro"] = _run(
        "grep -E '^(NAME|VERSION)=' /etc/os-release | tr '\\n' ' '"
    )
    info["cpu"] = {
        "model": _run(
            "lscpu | awk -F: '/Model name/{print $2; exit}' | xargs"
        ),
        "logical_cores": os.cpu_count(),
    }
    info["memory_gb"] = _run(
        "awk '/MemTotal/{printf \"%.2f\", $2/1024/1024}' /proc/meminfo"
    )
    info["disk_content"] = _run("df -h /content 2>/dev/null || df -h .")
  elif platform.system() == "Darwin":
    info["cpu"] = {
        "model": _run("sysctl -n machdep.cpu.brand_string"),
        "logical_cores": os.cpu_count(),
    }
    mem_bytes = _run("sysctl -n hw.memsize")
    try:
      info["memory_gb"] = f"{int(mem_bytes) / (1024**3):.2f}"
    except Exception:
      info["memory_gb"] = mem_bytes

  if shutil.which("nvidia-smi"):
    info["gpu"] = _run(
        "nvidia-smi --query-gpu=name,memory.total,driver_version"
        " --format=csv,noheader"
    )
  else:
    info["gpu"] = None

  for pkg in [
      "torch",
      "transformers",
      "litert-torch",
      "litert-torch-nightly",
      "ai-edge-litert",
      "ai-edge-litert-nightly",
      "litert-quantizer-nightly",
      "litert-lm-builder-nightly",
      "litert-converter",
      "litert-lm",
      "litert-lm-nightly",
      "ai-edge-litert-sdk-nvidia-nightly",
      "safetensors",
      "numpy",
      "torchao",
  ]:
    ver = _pkg_version(pkg)
    if ver is not None:
      info["packages"][pkg] = ver

  for tool in ["litert-lm", "vulkaninfo", "nvcc", "cmake", "uv"]:
    path = shutil.which(tool)
    if path:
      if tool == "litert-lm":
        info["cli_tools"][tool] = _run("litert-lm --version")
      elif tool == "nvcc":
        info["cli_tools"][tool] = _run("nvcc --version | tail -n 1")
      elif tool == "vulkaninfo":
        info["cli_tools"][tool] = _run(
            "vulkaninfo --summary 2>&1 | grep -E 'deviceName|apiVersion|driverInfo' | head -n 10"
        )
      else:
        info["cli_tools"][tool] = "present"
    else:
      info["cli_tools"][tool] = None

  return info


if __name__ == "__main__":
  data = collect()
  out = json.dumps(data, indent=2, ensure_ascii=False)
  if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
      f.write(out + "\n")
  print(out)
