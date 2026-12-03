"""logger.py — log_result(member, section, text_or_table)

بتضيف (append) نتيجة حقيقية لملف لوج العضو في cfg['paths']['docs'].
في الوضع local بتتعلّم تلقائيًا "local sample test (N images)" عشان مفيش حد يخلط بين نتايج العينة والتشغيل الكامل.
على Colab (mode=colab) بتتعلّم "FULL RUN (Colab)".

Usage:
    from logger import log_result, configure
    configure(cfg, sample_n=200)           # مرة واحدة في أول notebook
    log_result("Hady", "Task 3 - class counts", df)          # DataFrame -> جدول markdown
    log_result("Hady", "Task 3 - note", "some text")
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

MEMBER_FILES = {
    "Hady": "01_Hady_LOG.md",
    "Essa": "02_Essa_LOG.md",
    "Omar": "03_Omar_LOG.md",
    "Saudi": "04_Saudi_LOG.md",
    "Project": "PROJECT_LOG.md",
}

_STATE = {"docs": None, "mode": "local", "sample_n": None}


def configure(cfg: dict, sample_n: int | None = None) -> None:
    """بيحدد فين الـ docs وهل ده local sample ولا full run."""
    _STATE["docs"] = Path(cfg["paths"]["docs"])
    _STATE["mode"] = cfg["mode"]
    _STATE["sample_n"] = sample_n if sample_n is not None else cfg.get("sample_size")


def _label() -> str:
    if _STATE["mode"] == "colab":
        return "FULL RUN (Colab)"
    n = _STATE["sample_n"]
    return f"local sample test ({n} images)" if n else "local sample test"


def _to_text(obj) -> str:
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            return obj.to_markdown(index=False) if _has_tabulate() else "```\n" + obj.to_string(index=False) + "\n```"
        if isinstance(obj, pd.Series):
            return _to_text(obj.reset_index())
    except ImportError:
        pass
    if isinstance(obj, dict):
        return "\n".join(f"- **{k}**: {v}" for k, v in obj.items())
    return str(obj)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def log_result(member: str, section: str, text_or_table) -> Path:
    """Append إلى لوج العضو. بيرجّع مسار الملف."""
    if _STATE["docs"] is None:
        raise RuntimeError("logger.configure(cfg) لازم يتنادى الأول.")
    if member not in MEMBER_FILES:
        raise ValueError(f"member لازم يكون واحد من {list(MEMBER_FILES)}")
    docs = _STATE["docs"]
    docs.mkdir(parents=True, exist_ok=True)
    path = docs / MEMBER_FILES[member]
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    block = f"\n\n### 📊 نتيجة تلقائية — {section}\n> المصدر: **{_label()}** — {stamp}\n\n{_to_text(text_or_table)}\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(block)
    return path
