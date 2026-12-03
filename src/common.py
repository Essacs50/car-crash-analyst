"""common.py — shared helpers (coordinator). كل الـ notebooks والـ src بتستورد من هنا.

- load_config(mode)  : يقرا config.yaml ويرجّع dict مسارات جاهزة للوضع المطلوب ("colab" أو "local").
- set_seed(seed)     : seed ثابت لكل المكتبات.
- class_names()      : {id: final_name}
- print_env()        : يطبع versions + GPU info (الخلية الأولى في كل notebook).
"""
from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SRC_DIR.parent  # car_damage_project/ (محليًا) أو MyDrive/car_damage_project (على Colab)

PATH_KEYS = ["project_root", "raw_zip", "archive_dir", "sample_archive_dir", "dataset_dir", "dataset_zip",
             "data_work", "quarantine_dir", "reports", "runs", "models", "docs", "app"]


def detect_mode() -> str:
    """colab لو شغالين على Colab، غير كده local."""
    return "colab" if "google.colab" in sys.modules or os.path.exists("/content") and os.name != "nt" else "local"


def load_config(mode: str | None = None, config_path: str | os.PathLike | None = None) -> dict:
    """يرجّع config فيه كل المسارات كـ Path مطلقة + باقي الإعدادات.

    local: المسارات النسبية بتتحل نسبةً لمكان config.yaml.
    """
    cfg_path = Path(config_path) if config_path else DEFAULT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    mode = mode or detect_mode()
    section = dict(raw[mode])
    base = cfg_path.parent
    paths = {}
    for k in PATH_KEYS:
        v = section.get(k)
        if v is None:
            paths[k] = None
            continue
        p = Path(v)
        if not p.is_absolute():
            p = (base / p).resolve()
        paths[k] = p
    cfg = {k: v for k, v in raw.items() if k not in ("colab", "local")}
    cfg["mode"] = mode
    cfg["paths"] = paths
    cfg["sample_size"] = section.get("sample_size")
    cfg["class_names"] = {int(k): v for k, v in raw["class_names"].items()}
    cfg["config_path"] = cfg_path
    return cfg


def class_names(cfg: dict) -> dict[int, str]:
    return {i: v["final"] for i, v in cfg["class_names"].items()}


def source_to_id(cfg: dict) -> dict[str, int]:
    return {v["source"]: i for i, v in cfg["class_names"].items()}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def print_env() -> None:
    """يطبع versions + GPU (بديل !nvidia-smi لو مش Colab)."""
    print("python", sys.version.split()[0], "|", platform.platform())
    for pkg in ("numpy", "pandas", "PIL", "cv2", "yaml", "torch", "ultralytics", "gradio", "imagehash", "iterstrat"):
        try:
            m = __import__(pkg)
            print(f"{pkg:12s}", getattr(m, "__version__", "?"))
        except Exception:
            print(f"{pkg:12s} (not installed)")
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout)
    except Exception:
        print("nvidia-smi: not available (no GPU)")


def require_gpu() -> None:
    """للـ notebooks اللي محتاجة GPU: توقف برسالة واضحة."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("مفيش GPU! من القائمة: Runtime → Change runtime type → T4 GPU ثم Restart session وشغّل تاني.")
    print("GPU:", torch.cuda.get_device_name(0))


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
