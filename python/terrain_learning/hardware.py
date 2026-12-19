"""Hardware and training backend detection.

CPU training with the NumPy autodiff backend is always available.  PyTorch is
used only when importable and a device is selected from what PyTorch itself
reports as available (CUDA or ROCm builds both surface through
``torch.cuda.is_available()``); no GPU backend is ever assumed.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_kib() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _vulkan_devices() -> list[dict[str, Any]]:
    """Best-effort Vulkan device summary via vulkaninfo (never required)."""
    exe = shutil.which("vulkaninfo")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--summary"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    devices: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in out.splitlines():
        if line.startswith("GPU") and ":" in line:
            if current:
                devices.append(current)
            current = {"gpu": line.strip()}
        elif "deviceName" in line or "driverName" in line or "apiVersion" in line:
            parts = line.split("=", 1)
            if len(parts) == 2:
                current[parts[0].strip()] = parts[1].strip()
    if current:
        devices.append(current)
    return devices


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def detect_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": {
            "logical_cores": os.cpu_count() or 0,
            "model": _cpu_model(),
            "memory_kib": _mem_total_kib(),
        },
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "rocm": os.path.isdir("/opt/rocm"),
        "vulkan": _vulkan_devices(),
        "backends": {},
    }
    try:
        import numpy as np

        info["numpy_version"] = np.__version__
    except Exception:  # pragma: no cover - numpy is a hard dependency
        info["numpy_version"] = None

    if torch_available():
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            info["torch_version"] = torch.__version__
            info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
            info["torch_hip_version"] = getattr(torch.version, "hip", None)
            info["backends"]["torch"] = {
                "available": True,
                "device": "cuda" if cuda_available else "cpu",
                "device_name": torch.cuda.get_device_name(0) if cuda_available else None,
            }
        except Exception as exc:  # pragma: no cover
            info["backends"]["torch"] = {"available": False, "error": str(exc)}
    else:
        info["backends"]["torch"] = {"available": False, "reason": "torch not installed"}
    info["backends"]["numpy"] = {"available": True, "device": "cpu"}
    return info


def select_training_backend(requested: str = "auto") -> dict[str, Any]:
    """Resolve ``auto|numpy|torch`` to a concrete backend description."""
    req = (requested or "auto").lower()
    if req not in ("auto", "numpy", "torch"):
        raise ValueError(f"unknown training backend: {requested}")
    hw = detect_hardware()
    if req == "numpy":
        return {"backend": "numpy", "device": "cpu", "reason": "explicit"}
    if req == "torch":
        if not hw["backends"].get("torch", {}).get("available"):
            raise RuntimeError("torch backend requested but PyTorch is not available")
        return {"backend": "torch", "device": hw["backends"]["torch"]["device"], "reason": "explicit"}
    # auto: prefer torch only when available; numpy otherwise.
    if hw["backends"].get("torch", {}).get("available"):
        return {"backend": "torch", "device": hw["backends"]["torch"]["device"], "reason": "auto"}
    return {"backend": "numpy", "device": "cpu", "reason": "auto-fallback"}
