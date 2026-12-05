"""Registro del entorno de ejecucion para poder reproducir y comparar entre sistemas."""
import datetime
import importlib.metadata as md
import os
import platform

_PACKAGES = ["torch", "transformers", "accelerate", "sacrebleu", "bitsandbytes", "groq", "google-genai", "unbabel-comet"]


def collect() -> dict:
    pkgs = {}
    for name in _PACKAGES:
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    info = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "image": os.environ.get("BENCH_IMAGE"),
        "packages": pkgs,
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        pass
    return info
