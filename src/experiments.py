"""experiments.py — shared helper for reports/csv/experiments.csv  (Essa creates, Omar imports).

API (بسيط):
    from experiments import upsert_row, read_experiments
    upsert_row(cfg, "baseline_s_640", model="yolo11s.pt", imgsz=640, batch=16, epochs=50, patience=10, seed=42, ...)
    read_experiments(cfg)  -> DataFrame (columns = COLUMNS, بالترتيب ده دايمًا)

Rules:
  * run_name هو الـ key. لو موجود: بنحدّث الحقول اللي اتبعتت بس (القيم None بتتجاهل) — يعني Omar يكتب أعمدة التدريب
    وEssa تضيف أعمدة الـ eval من غير ما حد يمسح شغل التاني.
  * حقل مش في COLUMNS => ValueError (عشان الـ schema ما يتبعترش). لو محتاج عمود جديد ضيفه في COLUMNS هنا.
  * الكتابة atomic (tmp ثم replace) عشان Colab disconnect ما يبوّظش الملف.
  * best_run() بيختار بالـ *val* بس (never test).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

COLUMNS = ["run_name", "model", "imgsz", "batch", "epochs", "patience", "aug_notes", "imbalance_notes", "seed",
           "best_epoch", "val_precision", "val_recall", "val_map50", "val_map50_95", "test_map50", "test_map50_95",
           "weights_path", "notes"]
FILENAME = "experiments.csv"


def experiments_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["reports"]) / "csv" / FILENAME


def read_experiments(cfg: dict) -> pd.DataFrame:
    p = experiments_path(cfg)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(p, encoding="utf-8")
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    extra = [c for c in df.columns if c not in COLUMNS]
    return df[COLUMNS + extra]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def upsert_row(cfg: dict, run_name: str, **fields) -> pd.DataFrame:
    """يضيف/يحدّث صف الـ run. بيرجّع الجدول كله بعد التحديث."""
    bad = [k for k in fields if k not in COLUMNS or k == "run_name"]
    if bad:
        raise ValueError(f"unknown experiment field(s) {bad}. allowed: {COLUMNS[1:]}")
    df = read_experiments(cfg)
    fields = {k: v for k, v in fields.items() if v is not None}
    for k, v in fields.items():  # str(Path) etc.
        if isinstance(v, Path):
            fields[k] = str(v)
    idx = df.index[df.run_name == run_name]
    if len(idx):
        for k, v in fields.items():
            df[k] = df[k].astype(object)
            df.loc[idx, k] = v
    else:
        row = {c: pd.NA for c in df.columns}
        row.update({"run_name": run_name, **fields})
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row], columns=df.columns)
    _write(df, experiments_path(cfg))
    return df


def best_run(cfg: dict, metric: str = "val_map50_95"):
    """أحسن run بالـ val metric (ممنوع test). بيرجّع Series أو None."""
    if metric.startswith("test"):
        raise ValueError("model selection must use val metrics only, never test")
    df = read_experiments(cfg)
    v = pd.to_numeric(df[metric], errors="coerce")
    if v.notna().sum() == 0:
        return None
    return df.loc[v.idxmax()]
