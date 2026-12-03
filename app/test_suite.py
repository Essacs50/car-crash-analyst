"""test_suite.py - final app test suite used by notebooks/04_Saudi_App.ipynb (Saudi).

Categories (spec section 2, Member 4, step 4):
  unseen        real images the model did not train on (frozen *test* split when it exists; otherwise original
                validation images - on a local sample these are NOT guaranteed unseen, flagged in `source`)
  multi_damage  real images whose ground truth has >= 2 different damage classes
  no_damage     images that contain no car damage (synthesized scenes; user-supplied clean photos in
                app/test_images/no_damage/ are added automatically if present)
  low_quality   degraded copies (dark, very dark, blurred, tiny + heavy JPEG, noisy) of the unseen images
  error_paths   bad inputs (wrong type, corrupted, empty, huge, ...) - the app must answer with a clear message

Everything returns pandas DataFrames; annotated images are saved to disk.
"""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

import inference as inf

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ----------------------------------------------------------------------------- image collection
def _list_images(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).glob("*") if p.suffix.lower() in IMG_EXTS) if Path(d).is_dir() else []


def _yolo_gt(label_file: Path, names: dict[int, str]) -> list[str]:
    if not label_file.is_file():
        return []
    out = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            out.append(names.get(int(parts[0]), parts[0]))
    return out


def _val_json_gt(cfg: dict) -> dict[str, list[str]]:
    """filename -> list of FINAL class names, from the original validation annotations (read-only)."""
    src2final = {v["source"]: v["final"] for v in cfg["class_names"].values()}
    f = Path(cfg["paths"]["archive_dir"]) / "0Val_via_annos.json"
    if not f.is_file():
        return {}
    data = json.loads(f.read_text(encoding="utf-8"))
    return {k: [src2final.get(r["class"], r["class"]) for r in v.get("regions", [])] for k, v in data.items()}


def collect_real_images(cfg: dict, n_unseen: int = 4, n_multi: int = 3, seed: int = 42) -> dict:
    """Returns {"unseen": [(path, source_label, gt_list)], "multi_damage": [...]}."""
    rng = np.random.default_rng(seed)
    names = {i: v["final"] for i, v in cfg["class_names"].items()}
    ds = Path(cfg["paths"]["dataset_dir"])
    test_imgs = _list_images(ds / "images" / "test")
    pool: list[tuple[Path, str, list[str]]] = []
    if test_imgs:  # Colab / full run: the frozen test split is the honest "unseen" set
        for p in test_imgs:
            pool.append((p, "frozen test split", _yolo_gt(ds / "labels" / "test" / f"{p.stem}.txt", names)))
    else:          # local: original validation folder (read-only) + its JSON annotations
        gt = _val_json_gt(cfg)
        val_dir = Path(cfg["paths"]["archive_dir"]) / "validation" / "validation"
        for p in _list_images(val_dir):
            if p.name in gt:
                pool.append((p, "original validation folder (not guaranteed unseen)", gt[p.name]))
    if not pool:
        return {"unseen": [], "multi_damage": []}

    multi = [x for x in pool if len(set(x[2])) >= 2]
    rng.shuffle(multi)
    multi = multi[:n_multi]
    multi_names = {x[0].name for x in multi}
    rest = [x for x in pool if x[0].name not in multi_names]
    idx = rng.permutation(len(rest))[:n_unseen]
    return {"unseen": [rest[i] for i in sorted(idx)], "multi_damage": multi}


# ----------------------------------------------------------------------------- synthetic images
def synth_no_damage_images(size=(960, 640), seed: int = 42) -> dict[str, Image.Image]:
    """Scenes with no car damage at all: generated with numpy / PIL (no external data)."""
    rng = np.random.default_rng(seed)
    w, h = size
    out: dict[str, Image.Image] = {}

    out["blank_white"] = Image.new("RGB", size, (250, 250, 250))

    sky = np.linspace([90, 150, 235], [215, 235, 255], h)[:, None, :].repeat(w, axis=1).astype(np.uint8)
    img = Image.fromarray(sky)
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(h * 0.65), w, h], fill=(70, 130, 60))          # grass
    d.polygon([(w * 0.1, h * 0.65), (w * 0.25, h * 0.3), (w * 0.4, h * 0.65)], fill=(90, 90, 100))  # hill
    d.ellipse([w * 0.75, h * 0.08, w * 0.85, h * 0.08 + w * 0.1], fill=(255, 235, 120))              # sun
    out["landscape_synthetic"] = img

    arr = (rng.normal(128, 40, (h, w, 3))).clip(0, 255).astype(np.uint8)
    out["random_noise"] = Image.fromarray(arr)

    img = Image.new("RGB", size, (235, 230, 220))
    d = ImageDraw.Draw(img)
    for i in range(12):
        x, y = int(rng.integers(0, w - 150)), int(rng.integers(0, h - 150))
        d.rectangle([x, y, x + int(rng.integers(40, 150)), y + int(rng.integers(40, 150))],
                    fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    out["colored_boxes_synthetic"] = img
    return out


def degrade(img: Image.Image) -> dict[str, Image.Image]:
    """Low-quality / dark variants of one image."""
    w, h = img.size
    out = {"dark": ImageEnhance.Brightness(img).enhance(0.18),
           "very_dark": ImageEnhance.Brightness(img).enhance(0.06),
           "blurred": img.filter(ImageFilter.GaussianBlur(radius=max(4, w // 150)))}
    small = img.resize((max(32, w // 8), max(32, h // 8)), Image.BILINEAR).resize((w, h), Image.NEAREST)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=8)
    buf.seek(0)
    out["tiny_heavy_jpeg"] = Image.open(buf).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    noisy = arr + np.random.default_rng(42).normal(0, 45, arr.shape)
    out["noisy"] = Image.fromarray(noisy.clip(0, 255).astype(np.uint8))
    return out


# ----------------------------------------------------------------------------- running
def _row(category: str, name: str, source: str, res: inf.AnalysisResult, gt: list[str] | None = None,
         variant: str = "original", n_det_original: int | None = None) -> dict:
    det = res.detections
    return {
        "category": category, "image": name, "variant": variant, "source": source,
        "gt_boxes": None if gt is None else len(gt),
        "gt_classes": None if gt is None else ",".join(sorted(set(gt))),
        "n_det": res.n_detections,
        "pred_classes": ",".join(sorted(set(det["class"]))) if len(det) else "",
        "max_conf": float(det["confidence"].max()) if len(det) else None,
        "mean_conf": round(float(det["confidence"].mean()), 3) if len(det) else None,
        "n_det_on_original": n_det_original,
        "inference_ms": res.inference_ms, "ok": res.ok, "message": res.message,
    }


def _outcome(row: dict) -> str:
    if not row["ok"]:
        return "error"
    if row["category"] == "no_damage":
        return "clean (no detections)" if row["n_det"] == 0 else f"false alarm ({row['n_det']} boxes)"
    return "detected something" if row["n_det"] > 0 else "nothing above threshold"


def run_suite(cfg: dict, model, spec: inf.ModelSpec, charts_dir: Path, conf: float | None = None,
              iou: float | None = None, imgsz: int | None = None, device: str | None = None,
              n_unseen: int = 4, n_multi: int = 3, user_no_damage_dir: Path | None = None) -> pd.DataFrame:
    """Runs unseen / multi_damage / no_damage / low_quality and saves annotated outputs under charts_dir/<category>/."""
    charts_dir = Path(charts_dir)
    kw = dict(conf=conf, iou=iou, imgsz=imgsz, model=model, spec=spec, device=device)
    rows: list[dict] = []

    def run(category, name, src, img, gt=None, variant="original", n_orig=None):
        res = inf.analyze_image(img, **kw)
        stem = f"{Path(name).stem}__{variant}"
        if res.annotated is not None:
            outd = charts_dir / category
            outd.mkdir(parents=True, exist_ok=True)
            res.annotated.save(outd / f"{stem}.jpg", quality=90)
        r = _row(category, name, src, res, gt, variant, n_orig)
        r["outcome"] = _outcome(r)
        rows.append(r)
        return res

    real = collect_real_images(cfg, n_unseen, n_multi)
    base_results = {}
    for category in ("unseen", "multi_damage"):
        for path, src, gt in real[category]:
            res = run(category, path.name, src, path, gt)
            base_results[path.name] = (res.n_detections, path, src, gt)

    for name, img in synth_no_damage_images().items():
        run("no_damage", f"{name}.png", "synthesized (PIL/numpy)", img)
    for p in _list_images(user_no_damage_dir) if user_no_damage_dir else []:
        run("no_damage", p.name, "user-supplied clean photo", p)

    # low quality: degrade the first 2 unseen images (if there are any)
    for path, src, gt in real["unseen"][:2]:
        base_img, _ = inf.load_image(path)
        n_orig = base_results[path.name][0]
        for variant, img in degrade(base_img).items():
            run("low_quality", path.name, src, img, gt, variant, n_orig)

    return pd.DataFrame(rows)


def error_path_checks(model, spec: inf.ModelSpec) -> pd.DataFrame:
    """Feeds bad inputs to analyze_image and records the message the user would see."""
    tmp = Path(tempfile.mkdtemp(prefix="app_err_"))
    cases: list[tuple[str, object, str, bool]] = []  # (case, input, expected substring, expect_ok)

    (tmp / "notes.txt").write_text("not an image")
    cases.append(("wrong file type (.txt)", tmp / "notes.txt", "Unsupported file type", False))
    (tmp / "doc.pdf").write_bytes(b"%PDF-1.4 fake")
    cases.append(("wrong file type (.pdf)", tmp / "doc.pdf", "Unsupported file type", False))
    (tmp / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    cases.append(("corrupted image (.jpg with junk)", tmp / "broken.jpg", "corrupted", False))
    (tmp / "empty.png").write_bytes(b"")
    cases.append(("empty file", tmp / "empty.png", "empty", False))
    cases.append(("no image uploaded", None, "No image", False))
    cases.append(("file does not exist", tmp / "ghost.jpg", "not found", False))
    Image.new("RGB", (10, 10)).save(tmp / "tiny.png")
    cases.append(("image too small (10x10)", tmp / "tiny.png", "too small", False))
    Image.new("L", (12000, 9000), 0).save(tmp / "bomb.png")
    cases.append(("too many pixels (108 MP)", tmp / "bomb.png", "too large", False))
    Image.fromarray(np.zeros((3000, 5000, 3), dtype=np.uint8)).save(tmp / "huge.png")
    cases.append(("huge image 5000x3000 -> auto-downscale", tmp / "huge.png", "downscaled", True))
    cases.append(("blank image / no detections", Image.new("RGB", (640, 480), (255, 255, 255)), "No ", True))

    rows = []
    for name, inp, expect, expect_ok in cases:
        kw = {"conf": 0.9} if "blank" in name else {}
        res = inf.analyze_image(inp, model=model, spec=spec, **kw)
        shown = res.message if not res.ok else " | ".join([res.message] + res.notes)
        passed = (res.ok == expect_ok) and (expect.lower() in shown.lower())
        rows.append({"category": "error_paths", "case": name, "expected_ok": expect_ok, "got_ok": res.ok,
                     "message_shown_to_user": shown[:200], "passed": passed})

    # missing model file (separate: needs a bad spec, not a bad image)
    ok_img = Image.new("RGB", (320, 240), (120, 120, 120))
    res = inf.analyze_image(ok_img, spec=inf.ModelSpec(str(tmp / "no_such_dir" / "best.pt"), False, "test"))
    rows.append({"category": "error_paths", "case": "missing model file", "expected_ok": False, "got_ok": res.ok,
                 "message_shown_to_user": res.message[:200], "passed": (not res.ok) and "not found" in res.message})
    (tmp / "corrupt.pt").write_bytes(b"not a checkpoint")
    res = inf.analyze_image(ok_img, spec=inf.ModelSpec(str(tmp / "corrupt.pt"), False, "test"))
    rows.append({"category": "error_paths", "case": "corrupted model weights", "expected_ok": False,
                 "got_ok": res.ok, "message_shown_to_user": res.message[:200],
                 "passed": (not res.ok) and "Could not load" in res.message})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- contact sheet
def make_contact_sheet(charts_dir: Path, out_name: str = "contact_sheet.jpg", thumb: int = 280, cols: int = 4,
                       max_images: int = 24) -> Path | None:
    """Grid of the annotated outputs (one folder per category) for a quick visual check / the report."""
    charts_dir = Path(charts_dir)
    files = sorted(p for p in charts_dir.glob("*/*.jpg"))[:max_images]
    if not files:
        return None
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        im.thumbnail((thumb, thumb))
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 18)
        sheet.paste(im, (x, y + 18))
        d.text((x + 3, y + 3), f"{f.parent.name}/{f.stem}"[:44], fill=(255, 255, 255))
    out = charts_dir / out_name
    sheet.save(out, quality=88)
    return out
