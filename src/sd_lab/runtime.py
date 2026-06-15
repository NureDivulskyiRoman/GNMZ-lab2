from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import sys
from typing import Iterable


REQUIRED_PACKAGES = (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "peft",
    "safetensors",
    "huggingface_hub",
    "PIL",
)


def ensure_hf_token() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token
            return True
    except Exception:
        pass
    return False


def missing_modules(names: Iterable[str] = REQUIRED_PACKAGES) -> list[str]:
    missing: list[str] = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    return missing


def package_version(name: str) -> str | None:
    package_name = "Pillow" if name == "PIL" else name
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def gpu_info() -> dict[str, object]:
    try:
        import torch
    except Exception:
        return {"available": False, "reason": "torch is not installed"}

    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA is not available"}

    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "memory_gb": round(props.total_memory / (1024**3), 2),
        "cuda_runtime": torch.version.cuda,
    }


def doctor_payload(root: Path) -> dict[str, object]:
    modules = {name: package_version(name) for name in REQUIRED_PACKAGES}
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "project_root": str(root),
        "free_disk_gb": round(shutil.disk_usage(root).free / (1024**3), 2),
        "hf_token": ensure_hf_token(),
        "packages": modules,
        "missing_packages": [name for name, version in modules.items() if version is None],
        "gpu": gpu_info(),
    }


def print_doctor(root: Path, as_json: bool = False) -> int:
    payload = doctor_payload(root)
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("Environment")
    print(f"  Python: {payload['python']} ({payload['python_executable']})")
    print(f"  Platform: {payload['platform']}")
    print(f"  Free disk: {payload['free_disk_gb']} GB")
    print(f"  HF_TOKEN: {'configured' if payload['hf_token'] else 'not configured'}")
    print("Packages")
    for name, version in payload["packages"].items():
        print(f"  {name}: {version or 'MISSING'}")
    gpu = payload["gpu"]
    if gpu["available"]:
        print(f"GPU: {gpu['name']} ({gpu['memory_gb']} GB), CUDA {gpu['cuda_runtime']}")
        if float(gpu["memory_gb"]) < 8:
            print("WARNING: less than 8 GB VRAM; use Kaggle T4 for DreamBooth training.")
    else:
        print(f"GPU: unavailable ({gpu['reason']})")

    if platform.system() == "Windows" and sys.version_info >= (3, 12):
        print("WARNING: use Python 3.11 on Windows for the supported PyTorch/Diffusers setup.")
    if payload["missing_packages"]:
        print("Install dependencies with: python -m pip install -e .")
    return 0


def require_ml_stack() -> None:
    missing = missing_modules()
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"Missing Python packages: {joined}. Run: python -m pip install -e .")
