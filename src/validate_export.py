"""validate_export.py — Hady task 7: validate the EXPORTED files on disk (not the in-memory DataFrames).

كل check بيقرا من dataset_dir نفسه (images/, labels/, data.yaml) وبيقارن بـ duplicate_groups.csv و boxes_clean.csv
اللي اتحفظوا على disk. الناتج: DataFrame واحد صف لكل check -> final_validation_report.csv.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _check_image(p: Path) -> tuple[str, bool, str, str]:
    try:
        data = p.read_bytes()
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
        return str(p), True, "", hashlib.sha256(data).hexdigest()
    except Exception as e:  # noqa: BLE001
        return str(p), False, f"{type(e).__name__}: {e}", ""


def _row(check: str, n_checked: int, failures: list, note: str = "") -> dict:
    return {"check": check, "status": "PASS" if not failures else "FAIL", "n_checked": n_checked,
            "n_failed": len(failures), "details": (note + " " if note else "") + "; ".join(map(str, failures[:5]))}


def validate_export(dataset_dir: str | os.PathLike, class_names: dict[int, str], groups_csv: str | os.PathLike | None = None,
                    manifest_csv: str | os.PathLike | None = None, boxes_csv: str | os.PathLike | None = None,
                    report_csv: str | os.PathLike | None = None, workers: int = 8) -> pd.DataFrame:
    root = Path(dataset_dir)
    rows: list[dict] = []
    n_cls = len(class_names)

    # --- data.yaml
    fails = []
    ypath = root / "data.yaml"
    y = {}
    if not ypath.is_file():
        fails.append("data.yaml missing")
    else:
        y = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        names = {int(k): v for k, v in (y.get("names") or {}).items()} if isinstance(y.get("names"), dict) \
            else dict(enumerate(y.get("names") or []))
        if names != dict(class_names):
            fails.append(f"names mismatch: {names} != {class_names}")
        if int(y.get("nc", -1)) != n_cls:
            fails.append(f"nc={y.get('nc')} != {n_cls}")
        base = Path(y.get("path", "."))
        if not base.is_absolute():
            base = (ypath.parent / base)
        if base.resolve() != root.resolve():
            fails.append(f"path {y.get('path')} does not point to dataset_dir {root}")
        for sp in SPLITS:
            if y.get(sp) != f"images/{sp}" or not (root / "images" / sp).is_dir() or not (root / "labels" / sp).is_dir():
                fails.append(f"split '{sp}' entry/folder wrong")
    rows.append(_row("data.yaml loads, names==class_mapping, path/splits valid", 1, fails))

    # --- collect files
    imgs: dict[str, list[Path]] = {sp: [] for sp in SPLITS}
    lbls: dict[str, list[Path]] = {sp: [] for sp in SPLITS}
    for sp in SPLITS:
        d = root / "images" / sp
        if d.is_dir():
            imgs[sp] = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        d = root / "labels" / sp
        if d.is_dir():
            lbls[sp] = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
    all_imgs = [p for sp in SPLITS for p in imgs[sp]]
    counts = {sp: len(imgs[sp]) for sp in SPLITS}
    rows.append(_row("export is non-empty in all 3 splits", len(all_imgs), [f"{sp} empty" for sp in SPLITS if counts[sp] == 0],
                     note=f"images per split={counts}"))

    # --- 1) every image opens (full decode) + sha256 of exported bytes
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_check_image, all_imgs))
    bad = [f"{Path(p).name}: {e}" for p, ok, e, _ in res if not ok]
    rows.append(_row("every image opens (verify + full decode)", len(res), bad))
    sha = {p: h for p, ok, _, h in res if ok}

    # --- 2) image <-> label same stem, same split
    fails = []
    for sp in SPLITS:
        si = {p.stem for p in imgs[sp]}
        sl = {p.stem for p in lbls[sp]}
        fails += [f"{sp}: image without label {s}" for s in sorted(si - sl)]
        fails += [f"{sp}: label without image {s}" for s in sorted(sl - si)]
    rows.append(_row("every image has a label with the same stem (and no orphan labels)", len(all_imgs), fails))

    # --- 3) label rows
    f5, fid, frange, fbounds, n_rows, n_empty = [], [], [], [], 0, 0
    per_img_rows: dict[str, int] = {}
    for sp in SPLITS:
        for lp in lbls[sp]:
            lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            per_img_rows[lp.stem] = len(lines)
            n_empty += int(len(lines) == 0)
            for k, ln in enumerate(lines):
                n_rows += 1
                parts = ln.split()
                if len(parts) != 5:
                    f5.append(f"{sp}/{lp.name}:{k + 1} has {len(parts)} fields")
                    continue
                try:
                    cid_f = float(parts[0])
                    cid = int(cid_f)
                    v = [float(t) for t in parts[1:]]
                except ValueError:
                    f5.append(f"{sp}/{lp.name}:{k + 1} non-numeric")
                    continue
                if cid != cid_f or not (0 <= cid < n_cls):
                    fid.append(f"{sp}/{lp.name}:{k + 1} class {parts[0]}")
                if not all(0 < t <= 1 for t in v):
                    frange.append(f"{sp}/{lp.name}:{k + 1} values {parts[1:]}")
                else:
                    xc, yc, w, h = v
                    if xc - w / 2 < -1e-6 or yc - h / 2 < -1e-6 or xc + w / 2 > 1 + 1e-6 or yc + h / 2 > 1 + 1e-6:
                        fbounds.append(f"{sp}/{lp.name}:{k + 1} box exceeds image")
    rows.append(_row("every label row has exactly 5 fields (numeric)", n_rows, f5))
    rows.append(_row(f"class ids are integers in 0..{n_cls - 1}", n_rows, fid))
    rows.append(_row("xc,yc,w,h all in (0,1]", n_rows, frange))
    rows.append(_row("box edges stay inside image (xc±w/2, yc±h/2 in [0,1])", n_rows, fbounds))
    rows.append({"check": "INFO label files with zero rows (background images)", "status": "INFO", "n_checked": len(per_img_rows),
                 "n_failed": 0, "details": f"{n_empty} empty label files"})

    # --- 4) no image in two splits (filename, stem, and exact content)
    seen: dict[str, list[str]] = {}
    for sp in SPLITS:
        for p in imgs[sp]:
            seen.setdefault(p.stem, []).append(sp)
    fails = [f"{s} in {v}" for s, v in seen.items() if len(set(v)) > 1 or len(v) > 1]
    rows.append(_row("no image (by filename) appears in two splits / twice", len(all_imgs), fails))
    by_sha: dict[str, set] = {}
    for sp in SPLITS:
        for p in imgs[sp]:
            h = sha.get(str(p))
            if h:
                by_sha.setdefault(h, set()).add(sp)
    fails = [f"sha {h[:12]}… in {sorted(v)}" for h, v in by_sha.items() if len(v) > 1]
    rows.append(_row("no byte-identical image (SHA-256 of exported files) across splits", len(sha), fails))

    # --- 5) no duplicate group across splits (using duplicate_groups.csv from disk, not memory)
    if groups_csv and Path(groups_csv).is_file():
        g = pd.read_csv(groups_csv, usecols=["image", "duplicate_group_id"]).set_index("image")["duplicate_group_id"]
        exp = pd.DataFrame({"image": [p.name for p in all_imgs], "split": [p.parent.name for p in all_imgs]})
        exp["gid"] = exp["image"].map(g)
        miss = exp[exp.gid.isna()]["image"].tolist()
        multi = exp.groupby("gid")["split"].nunique()
        fails = [f"{gid} in {sorted(exp[exp.gid == gid]['split'].unique())}" for gid in multi[multi > 1].index]
        rows.append(_row("no duplicate group spans two splits", len(exp), fails + [f"no group for {m}" for m in miss]))
    else:
        rows.append({"check": "no duplicate group spans two splits", "status": "FAIL", "n_checked": 0, "n_failed": 1,
                     "details": "duplicate_groups.csv not found"})

    # --- 6) manifest consistency
    if manifest_csv and Path(manifest_csv).is_file():
        m = pd.read_csv(manifest_csv)
        disk = {p.name: p.parent.name for p in all_imgs}
        fails = [f"{r.image}: manifest {r.split} vs disk {disk.get(r.image)}" for r in m.itertuples() if disk.get(r.image) != r.split]
        fails += [f"{n} on disk but not in manifest" for n in disk if n not in set(m["image"])]
        rows.append(_row("split_manifest.csv matches exported folders exactly", len(m), fails))
    # --- 7) label rows == boxes_clean rows per image
    if boxes_csv and Path(boxes_csv).is_file():
        b = pd.read_csv(boxes_csv, usecols=["image"]).groupby("image").size()
        fails = []
        for p in all_imgs:
            exp_n = int(b.get(p.name, 0))
            if per_img_rows.get(p.stem, -1) != exp_n:
                fails.append(f"{p.name}: label rows {per_img_rows.get(p.stem)} != boxes_clean {exp_n}")
        rows.append(_row("label row counts == boxes_clean.csv per image", len(all_imgs), fails))

    rep = pd.DataFrame(rows, columns=["check", "status", "n_checked", "n_failed", "details"])
    if report_csv:
        Path(report_csv).parent.mkdir(parents=True, exist_ok=True)
        rep.to_csv(report_csv, index=False, encoding="utf-8")
    return rep
