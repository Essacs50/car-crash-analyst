"""data_prep.py — Hady (Data Engineering): inventory, parsing, matching, image facts, cleaning, YOLO conversion.

كل الدوال pure قدر الإمكان (بتاخد paths/DataFrames وترجّع DataFrames) والـ notebook بس بينادي ويعرض ويعمل log_result.

Pipeline (spec section 1 + Member 1 tasks 1-3):
    find_archive_root / prepare_archive     -> مكان الداتا (على Colab: copy + unzip لـ /content/archive)
    discover_sources / inventory            -> task 1: JSON files + image folders + counts
    load_annotations / match_records        -> task 2: parse + match by filename
    check_classes                           -> STRICT: أي class مش في الـ mapping => UnknownClassError (نوقف ونبلّغ)
    scan_images                             -> real width/height/EXIF + SHA-256 + pHash لكل صورة (cache في data_work)
    clean_regions                           -> task 3: polygon -> box + cleaning rules + logs
    make_review_overlays                    -> overlay PNG/JPG للـ boxes اللي محتاجة مراجعة يدوية
    decide_pool                             -> قرار الصور (background / exclude) + سبب لكل قرار
"""
from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_DIR_HINTS = ("dataset and coco", "dataset and sod")  # out of scope (spec section 0)


class UnknownClassError(RuntimeError):
    """بيتـrise لما يظهر class name مش في الـ mapping. مفيش auto-mapping — لازم قرار بشري."""


# ----------------------------------------------------------------------------------------------
# 0) Archive location / Colab unzip
# ----------------------------------------------------------------------------------------------
def find_archive_root(archive_dir: str | os.PathLike, max_depth: int = 3) -> Path | None:
    """بيرجّع الفولدر اللي فيه *annos*.json (حتى لو الـ zip فيه فولدر أب زيادة). None لو مش موجود."""
    base = Path(archive_dir)
    if not base.is_dir():
        return None
    stack = [(base, 0)]
    while stack:
        d, depth = stack.pop(0)
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        if any(e.is_file() and e.name.lower().endswith(".json") and "annos" in e.name.lower() for e in entries):
            return d
        if depth < max_depth:
            for e in entries:
                if e.is_dir() and not any(h in e.name.lower() for h in SKIP_DIR_HINTS):
                    stack.append((Path(e.path), depth + 1))
    return None


def prepare_archive(cfg: dict, verbose: bool = True) -> Path:
    """Colab: copy archive.zip من Drive لـ /content (local disk) ثم unzip — فقط لو الداتا مش موجودة أصلًا.
    Local: بيرجّع archive_dir (أو sample archive) مباشرة من غير نسخ.

    ليه copy الأول؟ قراءة 14k ملف صغير من Drive (FUSE) بطيئة جدًا؛ الـ zip ملف واحد كبير = قراءة تسلسلية سريعة،
    وبعدها الفك على الـ local disk.
    """
    paths = cfg["paths"]
    archive_dir = Path(paths["archive_dir"])
    root = find_archive_root(archive_dir)
    if root is not None:
        if verbose:
            print(f"[prepare_archive] already present -> {root} (skip unzip)")
        return root
    raw_zip = paths.get("raw_zip")
    if not raw_zip or not Path(raw_zip).is_file():
        raise FileNotFoundError(
            f"مفيش داتا في {archive_dir} ومفيش zip في {raw_zip}. ارفع archive.zip في MyDrive/car_damage_project/raw/")
    local_zip = archive_dir.parent / "_archive_copy.zip"
    archive_dir.mkdir(parents=True, exist_ok=True)
    if not local_zip.exists():
        if verbose:
            print(f"[prepare_archive] copying {raw_zip} -> {local_zip}")
        shutil.copyfile(raw_zip, local_zip)
    if verbose:
        print(f"[prepare_archive] unzipping -> {archive_dir}")
    n = 0
    with zipfile.ZipFile(local_zip) as zf:
        for m in zf.infolist():
            low = m.filename.lower()
            if any(h in low for h in SKIP_DIR_HINTS) or low.endswith(".ipynb"):
                continue  # out of scope / مش محتاجينه
            zf.extract(m, archive_dir)
            n += 1
    if verbose:
        print(f"[prepare_archive] extracted {n} members")
    try:
        local_zip.unlink()  # copy مؤقتة بتاعتنا على الـ local disk (مش الأصل على Drive)
    except OSError:
        pass
    root = find_archive_root(archive_dir)
    if root is None:
        raise FileNotFoundError(f"اتفكّ الـ zip بس مفيش *annos*.json جوه {archive_dir}")
    return root


def resolve_archive_dir(cfg: dict, use_sample: bool | None = None) -> Path:
    """local + sample => sample_archive_dir ؛ غير كده archive_dir (بعد prepare_archive على Colab)."""
    if use_sample is None:
        use_sample = cfg["mode"] == "local"
    if use_sample and cfg["mode"] == "local":
        p = cfg["paths"]["sample_archive_dir"]
        root = find_archive_root(p) if p else None
        if root is None:
            raise FileNotFoundError(f"مفيش sample في {p}. شغّل: python -X utf8 src/sample.py")
        return root
    return prepare_archive(cfg) if cfg["mode"] == "colab" else find_archive_root(cfg["paths"]["archive_dir"])


# ----------------------------------------------------------------------------------------------
# 1) Inventory
# ----------------------------------------------------------------------------------------------
@dataclass
class Source:
    origin: str          # "train" | "val" (الـ split الأصلي — بس بنستخدمه للـ inventory/الـ traceability، الـ pool واحد)
    json_path: Path
    image_dir: Path | None


def _count_images(d: Path) -> int:
    return sum(1 for e in os.scandir(d) if e.is_file() and Path(e.name).suffix.lower() in IMG_EXTS)


def discover_sources(root: str | os.PathLike) -> list[Source]:
    """يلاقي ملفات الـ annotations (اسمها فيه 'annos') وفولدر الصور المقابل لكل واحد.
    train: image/image أو image ؛ val: validation/validation أو validation."""
    root = Path(root)
    cand = {
        "train": [root / "image" / "image", root / "image", root / "train" / "train", root / "train"],
        "val": [root / "validation" / "validation", root / "validation", root / "val" / "val", root / "val"],
    }
    out: list[Source] = []
    for e in sorted(os.scandir(root), key=lambda e: e.name):
        if not (e.is_file() and e.name.lower().endswith(".json") and "annos" in e.name.lower()):
            continue
        low = e.name.lower()
        origin = "train" if "train" in low else "val" if "val" in low else Path(e.name).stem
        img_dir = next((c for c in cand.get(origin, []) if c.is_dir() and _count_images(c) > 0), None)
        out.append(Source(origin, Path(e.path), img_dir))
    if not out:
        raise FileNotFoundError(f"مفيش annotation JSON في {root}")
    return out


def load_annotations(sources: list[Source]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Parse JSON -> (records_df, regions_df, parse_problems).

    records_df: origin, image, n_regions_raw
    regions_df: origin, image, region_idx, class_src, all_x, all_y, n_x, n_y
    Accepts dict-keyed-by-image OR list-of-records.
    """
    rec_rows, reg_rows, problems = [], [], []
    for s in sources:
        with open(s.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = list(data.items()) if isinstance(data, dict) else [(r.get("name"), r) for r in data]
        for key, rec in items:
            name = rec.get("name") or key
            if not isinstance(rec.get("regions"), list):
                problems.append({"origin": s.origin, "image": name, "problem": "record has no 'regions' list"})
                regions = []
            else:
                regions = rec["regions"]
            if key != name:
                problems.append({"origin": s.origin, "image": name, "problem": f"dict key '{key}' != record name"})
            rec_rows.append({"origin": s.origin, "image": name, "n_regions_raw": len(regions)})
            for i, rg in enumerate(regions):
                ax, ay = rg.get("all_x"), rg.get("all_y")
                reg_rows.append({
                    "origin": s.origin, "image": name, "region_idx": i, "class_src": rg.get("class"),
                    "all_x": ax, "all_y": ay,
                    "n_x": len(ax) if isinstance(ax, list) else -1, "n_y": len(ay) if isinstance(ay, list) else -1,
                })
    return pd.DataFrame(rec_rows), pd.DataFrame(reg_rows), problems


def match_records(sources: list[Source], records_df: pd.DataFrame) -> dict:
    """Match record <-> image file by filename (exact).

    Returns dict:
      matched_df        : image, origin, path   (سجلات ليها صورة)
      records_no_image  : سجلات من غير صورة
      images_no_record  : صور من غير سجل (orphans)
      name_collisions   : نفس اسم الصورة في أكتر من origin (يوقّف التشغيل لأن الاسم هو الـ key)
    """
    disk: dict[tuple[str, str], Path] = {}
    for s in sources:
        if s.image_dir is None:
            continue
        for e in os.scandir(s.image_dir):
            if e.is_file() and Path(e.name).suffix.lower() in IMG_EXTS:
                disk[(s.origin, e.name)] = Path(e.path)
    rec_keys = set(zip(records_df["origin"], records_df["image"]))
    matched = [{"image": n, "origin": o, "path": str(disk[(o, n)])} for (o, n) in sorted(rec_keys) if (o, n) in disk]
    rec_no_img = [{"origin": o, "image": n} for (o, n) in sorted(rec_keys) if (o, n) not in disk]
    img_no_rec = [{"origin": o, "image": n, "path": str(p)} for (o, n), p in sorted(disk.items()) if (o, n) not in rec_keys]
    names = pd.Series([n for (_, n) in rec_keys])
    collisions = sorted(names[names.duplicated()].unique().tolist())
    stems = pd.Series([Path(n).stem for (_, n) in rec_keys])
    stem_coll = sorted(stems[stems.duplicated()].unique().tolist())
    return {
        "matched_df": pd.DataFrame(matched, columns=["image", "origin", "path"]),
        "records_no_image": pd.DataFrame(rec_no_img, columns=["origin", "image"]),
        "images_no_record": pd.DataFrame(img_no_rec, columns=["origin", "image", "path"]),
        "name_collisions": collisions,
        "stem_collisions": stem_coll,
    }


def inventory(root: str | os.PathLike, cfg: dict) -> dict:
    """Task 1 + 2 كاملة: sources, counts per origin, matching report. بيرجّع dict فيه الـ DataFrames."""
    sources = discover_sources(root)
    records_df, regions_df, problems = load_annotations(sources)
    m = match_records(sources, records_df)
    if m["name_collisions"] or m["stem_collisions"]:
        raise RuntimeError(f"تصادم أسماء صور بين train/val (لازم قرار): {(m['name_collisions'] + m['stem_collisions'])[:10]}")
    rows = []
    for s in sources:
        rec = records_df[records_df.origin == s.origin]
        reg = regions_df[regions_df.origin == s.origin]
        rows.append({
            "origin": s.origin, "annotation_file": s.json_path.name,
            "image_folder": str(s.image_dir.relative_to(root)) if s.image_dir else None,
            "images_on_disk": _count_images(s.image_dir) if s.image_dir else 0,
            "records": len(rec), "regions": len(reg),
            "records_without_regions": int((rec.n_regions_raw == 0).sum()),
        })
    tot = {"origin": "TOTAL", "annotation_file": "", "image_folder": ""}
    for k in ("images_on_disk", "records", "regions", "records_without_regions"):
        tot[k] = sum(r[k] for r in rows)
    rows.append(tot)
    inv_df = pd.DataFrame(rows)
    src_to_final = {v["source"]: v["final"] for v in cfg["class_names"].values()}
    cls = (regions_df.groupby(["origin", "class_src"]).size().unstack(0, fill_value=0))
    cls["total"] = cls.sum(axis=1)
    cls.insert(0, "final_name", [src_to_final.get(c, "??? UNKNOWN") for c in cls.index])
    return {"sources": sources, "inventory_df": inv_df, "class_counts_df": cls.reset_index(),
            "records_df": records_df, "regions_df": regions_df, "parse_problems": problems, **m}


# ----------------------------------------------------------------------------------------------
# 2) Class mapping (STRICT) + class_mapping.json
# ----------------------------------------------------------------------------------------------
def check_classes(regions_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """أي class_src مش في الـ mapping => UnknownClassError بتفاصيل (بنوقف — مفيش mapping مخترع)."""
    known = {v["source"] for v in cfg["class_names"].values()}
    seen = regions_df["class_src"].map(lambda x: x if isinstance(x, str) else repr(x))
    unknown = sorted(set(seen) - known)
    if unknown:
        lines = []
        for u in unknown:
            n = int((seen == u).sum())
            ex = regions_df.loc[seen == u, "image"].head(3).tolist()
            close = difflib.get_close_matches(u, sorted(known), n=2, cutoff=0.6)
            lines.append(f"  - {u!r}: {n} regions, e.g. {ex}; أقرب أسماء معروفة: {close}")
        raise UnknownClassError("STOP — أسماء classes مش في الـ mapping (متعملش mapping بدون قرار بشري):\n" + "\n".join(lines))
    return seen.value_counts().rename_axis("class_src").reset_index(name="regions")


def write_class_mapping(cfg: dict, out_path: str | os.PathLike) -> Path:
    mapping = {str(i): {"source_name": v["source"], "final_name": v["final"]} for i, v in sorted(cfg["class_names"].items())}
    out = {"classes": mapping,
           "source_to_id": {v["source"]: i for i, v in cfg["class_names"].items()},
           "final_names": {str(i): v["final"] for i, v in sorted(cfg["class_names"].items())}}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


# ----------------------------------------------------------------------------------------------
# 3) Image facts: real size + EXIF + SHA-256 + pHash  (single pass, cached)
# ----------------------------------------------------------------------------------------------
def _image_facts(path: str) -> dict:
    out = {"path": path, "file_size": None, "width": None, "height": None, "exif_orientation": 1,
           "sha256": None, "phash": None, "open_ok": False, "error": ""}
    try:
        import imagehash
        data = Path(path).read_bytes()
        out["file_size"] = len(data)
        out["sha256"] = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            im.load()                       # decode كامل: لو الصورة تالفة هيفشل هنا
            out["width"], out["height"] = im.size   # الأبعاد الحقيقية المخزّنة (قبل أي EXIF rotation)
            try:
                out["exif_orientation"] = int(im.getexif().get(0x0112, 1) or 1)
            except Exception:
                out["exif_orientation"] = 1
            out["phash"] = str(imagehash.phash(im))  # 64-bit => 16 hex chars
        out["open_ok"] = True
    except Exception as e:  # noqa: BLE001 — أي مشكلة فتح = صورة تالفة => تتسجّل وتتستبعد
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def scan_images(matched_df: pd.DataFrame, cache_path: str | os.PathLike | None = None, workers: int | None = None,
                progress: bool = True) -> pd.DataFrame:
    """facts لكل صورة. الـ cache (CSV) بيتـreuse بس لو path + file_size متطابقين (الـ hashing غالي ~دقايق)."""
    cache = pd.DataFrame()
    if cache_path and Path(cache_path).is_file():
        cache = pd.read_csv(cache_path, dtype={"sha256": str, "phash": str}).drop(columns=["image", "origin"], errors="ignore")
    todo = matched_df.copy()
    if len(cache):
        sizes = {p: os.path.getsize(p) for p in todo["path"]}
        ok = cache.merge(todo[["path"]], on="path")
        ok = ok[ok["open_ok"].astype(bool) & (ok["path"].map(sizes) == ok["file_size"])]
        todo = todo[~todo["path"].isin(set(ok["path"]))]
        cache = ok
    rows = []
    if len(todo):
        workers = workers or min(8, (os.cpu_count() or 2))
        paths = todo["path"].tolist()
        it = ThreadPoolExecutor(max_workers=workers).map(_image_facts, paths)
        if progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(it, total=len(paths), desc="scan_images (size+SHA256+pHash)")
            except ImportError:
                pass
        rows = list(it)
    new = pd.DataFrame(rows)
    parts = [d for d in (cache, new) if len(d)]
    facts = pd.concat(parts, ignore_index=True)
    facts = matched_df.merge(facts, on="path", how="left")
    facts["phash"] = facts["phash"].astype("string")
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        facts.to_csv(cache_path, index=False, encoding="utf-8")
    return facts


# ----------------------------------------------------------------------------------------------
# 4) Cleaning: polygon -> box -> rules -> YOLO
# ----------------------------------------------------------------------------------------------
def polygon_to_box(all_x, all_y) -> tuple[float, float, float, float]:
    return float(min(all_x)), float(min(all_y)), float(max(all_x)), float(max(all_y))


def _fmt(v) -> str:
    if v is None:
        return ""
    return ",".join(f"{x:g}" for x in v) if isinstance(v, (list, tuple)) else str(v)


def clean_regions(regions_df: pd.DataFrame, facts_df: pd.DataFrame, cfg: dict) -> dict:
    """يطبّق قواعد الـ cleaning (spec section 1) على كل region.

    الترتيب لكل region:
      1) structure: all_x/all_y لازم lists أرقام، len(all_x)==len(all_y)، >=1 نقطة  -> exclude
      2) polygon -> box (min/max)
      3) raw width/height <= 0                                  -> exclude  (reason zero_or_negative_size)
      4) overflow (px) = max(0, -x_min, -y_min, x_max-W, y_max-H)
           > tolerance (5) -> manual_review (مش بنصلّح) + مستبعد لحد المراجعة
           0 < overflow <= 5 -> clip لحدود الصورة + correction_log
      5) بعد الـ clip: width/height <= 0                        -> exclude  (reason degenerate_after_clip)
      6) YOLO normalized (x_center, y_center, w, h)/(W,H) بـ 6 decimals

    الحدود: [0, W] x [0, H] (إحداثيات متصلة؛ x_max == W مقبولة => normalized 1.0).
    """
    tol = float(cfg["cleaning"]["clip_tolerance_px"])
    src2id = {v["source"]: i for i, v in cfg["class_names"].items()}
    id2final = {i: v["final"] for i, v in cfg["class_names"].items()}
    dims = facts_df.set_index(["origin", "image"])[["width", "height", "open_ok"]].to_dict("index")

    kept, corr, excl, review = [], [], [], []
    for r in regions_df.itertuples(index=False):
        cls_src = r.class_src
        cid = src2id[cls_src]  # check_classes اتنادى قبل كده
        cname = id2final[cid]
        base = {"image": r.image, "origin": r.origin, "region_idx": r.region_idx, "class_id": cid, "class_name": cname}
        old = f"x={_fmt(r.all_x)} | y={_fmt(r.all_y)}"
        d = dims.get((r.origin, r.image))
        if d is None or not d["open_ok"]:
            excl.append({**base, "old_coords": old[:200], "new_coords": "", "reason": "image_unreadable_or_missing"})
            continue
        W, H = int(d["width"]), int(d["height"])
        ax, ay = r.all_x, r.all_y
        if not (isinstance(ax, list) and isinstance(ay, list)) or len(ax) != len(ay) or len(ax) == 0 \
                or not all(isinstance(v, (int, float)) for v in list(ax) + list(ay)):
            reason = "len(all_x) != len(all_y)" if (isinstance(ax, list) and isinstance(ay, list) and len(ax) != len(ay)) \
                else "invalid_or_empty_polygon"
            excl.append({**base, "old_coords": old[:200], "new_coords": "", "reason": reason})
            continue
        x0, y0, x1, y1 = polygon_to_box(ax, ay)
        if (x1 - x0) <= 0 or (y1 - y0) <= 0:
            excl.append({**base, "old_coords": f"{x0:g},{y0:g},{x1:g},{y1:g}", "new_coords": "",
                         "reason": "zero_or_negative_size (width or height <= 0)"})
            continue
        sides = {"left": -x0, "top": -y0, "right": x1 - W, "bottom": y1 - H}
        overflow = max(0.0, *sides.values())
        if overflow > tol:
            worst = max(sides, key=sides.get)
            review.append({**base, "img_w": W, "img_h": H, "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1,
                           "overflow_px": overflow, "worst_side": worst, "overlay_path": ""})
            excl.append({**base, "old_coords": f"{x0:g},{y0:g},{x1:g},{y1:g}", "new_coords": "",
                         "reason": f"overflow {overflow:g}px > {tol:g}px tolerance -> manual_review (excluded until reviewed)"})
            continue
        cx0, cy0, cx1, cy1 = max(x0, 0.0), max(y0, 0.0), min(x1, float(W)), min(y1, float(H))
        clipped = overflow > 0
        if clipped:
            corr.append({**base, "old_coords": f"{x0:g},{y0:g},{x1:g},{y1:g}", "new_coords": f"{cx0:g},{cy0:g},{cx1:g},{cy1:g}",
                         "reason": f"clipped to image bounds ({W}x{H}); overflow {overflow:g}px <= {tol:g}px"})
        if (cx1 - cx0) <= 0 or (cy1 - cy0) <= 0:
            excl.append({**base, "old_coords": f"{x0:g},{y0:g},{x1:g},{y1:g}", "new_coords": f"{cx0:g},{cy0:g},{cx1:g},{cy1:g}",
                         "reason": "degenerate_after_clip (width or height <= 0)"})
            continue
        xc, yc = (cx0 + cx1) / 2 / W, (cy0 + cy1) / 2 / H
        bw, bh = (cx1 - cx0) / W, (cy1 - cy0) / H
        xc, yc, bw, bh = (round(v, 6) for v in (xc, yc, bw, bh))
        if min(xc, yc, bw, bh) <= 0 or max(xc, yc, bw, bh) > 1:  # حماية ضد التقريب
            excl.append({**base, "old_coords": f"{x0:g},{y0:g},{x1:g},{y1:g}", "new_coords": "",
                         "reason": "normalized_value_out_of_(0,1]_after_rounding"})
            continue
        kept.append({**base, "img_w": W, "img_h": H, "x_min": cx0, "y_min": cy0, "x_max": cx1, "y_max": cy1,
                     "x_center": xc, "y_center": yc, "width": bw, "height": bh, "clipped": clipped})
    cols_log = ["image", "origin", "region_idx", "class_id", "class_name", "old_coords", "new_coords", "reason"]
    kept_cols = ["image", "origin", "region_idx", "class_id", "class_name", "img_w", "img_h", "x_min", "y_min", "x_max",
                 "y_max", "x_center", "y_center", "width", "height", "clipped"]
    rev_cols = ["image", "origin", "region_idx", "class_id", "class_name", "img_w", "img_h", "x_min", "y_min", "x_max",
                "y_max", "overflow_px", "worst_side", "overlay_path"]
    return {
        "boxes_clean": pd.DataFrame(kept, columns=kept_cols),
        "correction_log": pd.DataFrame(corr, columns=cols_log),
        "exclusion_log": pd.DataFrame(excl, columns=cols_log),
        "manual_review": pd.DataFrame(review, columns=rev_cols),
    }


def make_review_overlays(manual_review: pd.DataFrame, regions_df: pd.DataFrame, facts_df: pd.DataFrame,
                         out_dir: str | os.PathLike, rel_to: str | os.PathLike | None = None, max_n: int | None = None) -> pd.DataFrame:
    """لكل region محتاجة مراجعة: صورة overlay (padding حوالين الصورة عشان الـ overflow يبان).
    أحمر = الـ polygon + الـ box المشكوك فيه ؛ أصفر = حدود الصورة ؛ أخضر = باقي regions الصورة."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mr = manual_review.copy()
    paths = facts_df.set_index(["origin", "image"])["path"].to_dict()
    reg_by_img = {k: g for k, g in regions_df.groupby(["origin", "image"])}
    for i, row in enumerate(mr.itertuples()):
        if max_n is not None and i >= max_n:
            break
        pad = int(max(40, row.overflow_px + 20))
        with Image.open(paths[(row.origin, row.image)]) as im:
            canvas = ImageOps.expand(im.convert("RGB"), border=pad, fill=(40, 40, 40))
        dr = ImageDraw.Draw(canvas)
        W, H = row.img_w, row.img_h
        dr.rectangle([pad, pad, pad + W, pad + H], outline=(255, 215, 0), width=max(2, W // 400))
        for rg in reg_by_img[(row.origin, row.image)].itertuples():
            if not (isinstance(rg.all_x, list) and isinstance(rg.all_y, list) and len(rg.all_x) == len(rg.all_y) >= 2):
                continue
            pts = [(x + pad, y + pad) for x, y in zip(rg.all_x, rg.all_y)]
            is_bad = rg.region_idx == row.region_idx
            dr.line(pts + [pts[0]], fill=(255, 0, 0) if is_bad else (0, 200, 0), width=max(2, W // 300) if is_bad else 1)
        dr.rectangle([row.x_min + pad, row.y_min + pad, row.x_max + pad, row.y_max + pad], outline=(255, 0, 0),
                     width=max(2, W // 400))
        dr.text((pad + 5, 5), f"{row.image} r{row.region_idx} {row.class_name} overflow={row.overflow_px:g}px ({row.worst_side})",
                fill=(255, 255, 255))
        # تصغير لو ضخمة
        scale = 1400 / max(canvas.size)
        if scale < 1:
            canvas = canvas.resize((int(canvas.width * scale), int(canvas.height * scale)))
        fn = out_dir / f"{Path(row.image).stem}__r{row.region_idx}.jpg"
        canvas.save(fn, quality=85)
        mr.at[row.Index, "overlay_path"] = str(fn.relative_to(rel_to)) if rel_to else str(fn)
    return mr


# ----------------------------------------------------------------------------------------------
# 5) Pool decisions (images with zero valid boxes etc.)
# ----------------------------------------------------------------------------------------------
def decide_pool(records_df: pd.DataFrame, facts_df: pd.DataFrame, boxes_clean: pd.DataFrame, exclusion_log: pd.DataFrame,
                manual_review: pd.DataFrame, cfg: dict, images_no_record: pd.DataFrame | None = None,
                records_no_image: pd.DataFrame | None = None) -> dict:
    """يقرر أي صور تدخل الـ pool، ويسجّل سبب كل استبعاد على مستوى الصورة (region_idx فاضي).

    السياسات (cfg['cleaning']، بقيم default هنا لو المفتاح مش موجود):
      background_policy        = "keep_empty_records" :
            سجل أصلي regions=[] => صورة بدون ضرر => تدخل كـ background (label file فاضي) عشان تقلل الـ false positives.
      partial_image_policy     = "drop_image_on_review" :
            لو أي region في الصورة راحت manual_review (box حقيقي بس إحداثياته بايظة) => نستبعد الصورة كلها لحد المراجعة،
            لأن إبقاءها بباقي الـ boxes بس معناه إن ضرر حقيقي يتعلّم كـ background (label noise / false-negative supervision).
            القيمة البديلة "keep_image" = ننفّذ spec حرفيًا (نستبعد الـ box بس).
      images where ALL regions were removed by cleaning (not originally empty) => دايمًا مستبعدة (مش background): فيها ضرر مش متعلّم.
      invalid/zero-size regions في صورة فيها boxes سليمة تانية => نشيل الـ region بس (junk annotation) والصورة تفضل.
    """
    cl = cfg.get("cleaning", {})
    bg_policy = cl.get("background_policy", "keep_empty_records")
    partial = cl.get("partial_image_policy", "drop_image_on_review")
    n_kept = boxes_clean.groupby(["origin", "image"]).size()
    n_review = manual_review.groupby(["origin", "image"]).size() if len(manual_review) else pd.Series(dtype=int)
    n_excl = exclusion_log.groupby(["origin", "image"]).size() if len(exclusion_log) else pd.Series(dtype=int)
    rec = records_df.set_index(["origin", "image"])["n_regions_raw"]
    rev_idx = {k: ",".join(str(int(i)) for i in g["region_idx"]) for k, g in manual_review.groupby(["origin", "image"])} \
        if len(manual_review) else {}
    decisions = []
    for r in facts_df.itertuples(index=False):
        key = (r.origin, r.image)
        raw = int(rec.get(key, 0))
        nk, nr, ne = int(n_kept.get(key, 0)), int(n_review.get(key, 0)), int(n_excl.get(key, 0))
        code = ""
        if not r.open_ok:
            dec, code, reason = "exclude", "broken_jpeg", f"broken_jpeg: image unreadable ({r.error})"
        elif raw == 0:
            if bg_policy == "keep_empty_records":
                dec, reason = "keep_background", "original record has 0 regions -> background image (empty label file)"
            else:
                dec, code, reason = "exclude", "empty_record_excluded", "original record has 0 regions; background_policy=exclude"
        elif nr > 0 and partial == "drop_image_on_review":
            dec, code = "exclude", "manual_review_box"
            reason = (f"manual_review_box: region(s) {rev_idx.get(key, '?')} overflow > tolerance; "
                      "whole image held out until reviewed (partial_image_policy)")
        elif nk == 0:
            dec, code = "exclude", "all_regions_invalid"
            reason = f"all_regions_invalid: all {raw} region(s) removed by cleaning (damage present but no valid label) -> not used as background"
        else:
            dec, reason = "keep", "" if ne == 0 else f"{ne} invalid region(s) dropped, {nk} valid kept"
        decisions.append({"image": r.image, "origin": r.origin, "n_regions_raw": raw, "n_boxes_kept": nk,
                          "n_review": nr, "n_excluded_regions": ne, "decision": dec, "reason_code": code, "reason": reason})
    dec_df = pd.DataFrame(decisions)
    extra = []
    if images_no_record is not None and len(images_no_record):
        for r in images_no_record.itertuples():
            extra.append({"image": r.image, "origin": r.origin, "n_regions_raw": -1, "n_boxes_kept": 0, "n_review": 0,
                          "n_excluded_regions": 0, "decision": "exclude", "reason_code": "no_annotation_record",
                          "reason": "no_annotation_record: image has no annotation record (can't tell if background or unlabeled)"})
    if records_no_image is not None and len(records_no_image):
        for r in records_no_image.itertuples():
            extra.append({"image": r.image, "origin": r.origin, "n_regions_raw": -1, "n_boxes_kept": 0, "n_review": 0,
                          "n_excluded_regions": 0, "decision": "exclude", "reason_code": "no_image_file",
                          "reason": "no_image_file: annotation record without image file"})
    if extra:
        dec_df = pd.concat([dec_df, pd.DataFrame(extra)], ignore_index=True)
    pool = dec_df[dec_df.decision.isin(["keep", "keep_background"])]
    return {"decisions_df": dec_df, "pool_df": pool.reset_index(drop=True)}


def reason_code(reason: str) -> str:
    """كود مختصر لسبب الاستبعاد (region-level أو image-level)."""
    r = reason.lower()
    for key, code in (("overflow", "manual_review_box"), ("manual_review_box", "manual_review_box"), ("broken_jpeg", "broken_jpeg"),
                      ("unreadable", "broken_jpeg"), ("len(all_x)", "len_mismatch"), ("zero_or_negative", "zero_size"),
                      ("degenerate", "zero_size"), ("invalid_or_empty", "invalid_polygon"), ("all_regions_invalid", "all_regions_invalid"),
                      ("no_annotation_record", "no_annotation_record"), ("no_image_file", "no_image_file")):
        if key in r:
            return code
    return "other"


def image_level_exclusions(decisions_df: pd.DataFrame) -> pd.DataFrame:
    """صفوف بنفس شكل exclusion_log للصور المستبعدة (region_idx فاضي = على مستوى الصورة)."""
    ex = decisions_df[decisions_df.decision == "exclude"]
    return pd.DataFrame({"image": ex.image, "origin": ex.origin, "region_idx": "", "class_id": "", "class_name": "",
                         "old_coords": "", "new_coords": "", "reason": "IMAGE-LEVEL: " + ex.reason}).reset_index(drop=True)


def quarantine_images(decisions_df: pd.DataFrame, facts_df: pd.DataFrame, images_no_record,
                      quarantine_dir, archive_dir=None) -> pd.DataFrame:
    """COPY (مش move ومش delete) كل صورة مستبعدة لـ <quarantine_dir>/<reason_code>/<image>. الأصل ما بيتلمسش.
    بيرجّع quarantine_manifest: image, origin, reason_code, reason, src_path, quarantine_path, size_ok."""
    qdir = Path(quarantine_dir)
    if archive_dir is not None:
        a = Path(archive_dir).resolve()
        if qdir.resolve() == a or a in qdir.resolve().parents:
            raise ValueError("quarantine_dir لازم يكون بره الـ archive الأصلي!")
    src = {(r.origin, r.image): r.path for r in facts_df.itertuples()}
    if images_no_record is not None and len(images_no_record):
        src.update({(r.origin, r.image): r.path for r in images_no_record.itertuples()})
    rows = []
    for r in decisions_df[decisions_df.decision == "exclude"].itertuples():
        p = src.get((r.origin, r.image))
        if not p or not Path(p).is_file():
            continue                       # record بدون ملف صورة: مفيش حاجة تتنسخ
        dst = qdir / r.reason_code / r.image
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
        rows.append({"image": r.image, "origin": r.origin, "reason_code": r.reason_code, "reason": r.reason,
                     "src_path": str(p), "quarantine_path": str(dst),
                     "size_ok": dst.stat().st_size == Path(p).stat().st_size})
    return pd.DataFrame(rows, columns=["image", "origin", "reason_code", "reason", "src_path", "quarantine_path", "size_ok"])


def labels_from_boxes(boxes_clean: pd.DataFrame) -> dict[str, list[str]]:
    """image -> [ 'cid xc yc w h' ... ] (6 decimals)."""
    out: dict[str, list[str]] = {}
    for r in boxes_clean.itertuples(index=False):
        out.setdefault(r.image, []).append(f"{int(r.class_id)} {r.x_center:.6f} {r.y_center:.6f} {r.width:.6f} {r.height:.6f}")
    return out
