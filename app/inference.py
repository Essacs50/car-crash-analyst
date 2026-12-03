"""inference.py - reusable inference logic for the AI Car Crash Analyst app (Saudi).

No Gradio import here on purpose, so the logic can be unit-tested and reused from notebooks
without launching a UI.

Main entry points
-----------------
resolve_model_path()   -> ModelSpec   where is the weights file, and is it only the demo model?
load_model(spec)       -> YOLO        cached, thread-safe
analyze_image(...)     -> AnalysisResult   never raises for user errors; returns .ok / .error instead
benchmark_model(...)   -> dict        latency / throughput numbers
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

# --------------------------------------------------------------------------------------
# Constants (all limits in one place)
# --------------------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_FILE_MB = 25            # reject files bigger than this before decoding
MAX_PIXELS = 100_000_000    # reject images with more pixels than this (decompression-bomb guard)
MAX_SIDE = 2048             # longer side is downscaled to this before inference (with a message)
MIN_SIDE = 32               # smaller than this is useless for detection

DEFAULT_CONF = 0.25         # confidence threshold
DEFAULT_IOU = 0.45          # NMS IoU threshold
DEFAULT_IMGSZ = 640         # same as the training baseline (yolo11s, imgsz=640)
IMGSZ_CHOICES = (320, 640, 960, 1024, 1280)

ENV_MODEL_VAR = "CAR_DAMAGE_MODEL"
DEMO_MODEL_NAME = "yolo11n.pt"
DEMO_WARNING = ("DEMO MODEL - not trained on car damage. The weights are the stock YOLO11n (COCO, 80 everyday "
                "object classes), so the boxes below are NOT damage detections. Put the trained weights at "
                "`models/best.pt` (or set the CAR_DAMAGE_MODEL env var) to get real results.")

DETECTION_COLUMNS = ["#", "class", "confidence", "x1", "y1", "x2", "y2", "width_px", "height_px", "area_%_of_image"]
COUNT_COLUMNS = ["class", "count", "mean_conf", "max_conf"]


# --------------------------------------------------------------------------------------
# Errors that carry a message that is safe to show to the end user
# --------------------------------------------------------------------------------------
class AppError(Exception):
    """Base class: str(e) is a user-facing message."""


class InvalidImageError(AppError):
    pass


class ModelNotFoundError(AppError):
    pass


class ModelLoadError(AppError):
    pass


# --------------------------------------------------------------------------------------
# Model resolution + loading
# --------------------------------------------------------------------------------------
@dataclass
class ModelSpec:
    path: str                  # file path, or the bare name "yolo11n.pt" (ultralytics downloads it)
    is_demo: bool
    source: str                # human readable: where did the path come from
    warnings: list[str] = field(default_factory=list)


def _read_app_config(app_dir: Path) -> dict:
    cfg_file = app_dir / "app_config.json"
    if cfg_file.is_file():
        try:
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def get_app_defaults(app_dir: Path = APP_DIR) -> dict:
    """conf / iou / imgsz defaults, optionally overridden by app/app_config.json."""
    cfg = _read_app_config(app_dir)
    return {
        "conf": float(cfg.get("conf", DEFAULT_CONF)),
        "iou": float(cfg.get("iou", DEFAULT_IOU)),
        "imgsz": int(cfg.get("imgsz", DEFAULT_IMGSZ)),
    }


def resolve_model_path(extra_dirs: Sequence[os.PathLike | str] = (), app_dir: Path = APP_DIR,
                       env: dict | None = None) -> ModelSpec:
    """Find the weights. Order:
       1. env var CAR_DAMAGE_MODEL
       2. "model_path" in app/app_config.json
       3. best.pt next to app.py, app/models/best.pt, <project>/models/best.pt, <extra_dirs>/best.pt
       4. fallback: stock yolo11n.pt (demo) -> is_demo=True
    A path given explicitly (1 or 2) that does not exist is NOT fatal: a warning is recorded and the search continues.
    """
    env = os.environ if env is None else env
    warnings: list[str] = []

    explicit = []
    if env.get(ENV_MODEL_VAR):
        explicit.append((env[ENV_MODEL_VAR], f"env var {ENV_MODEL_VAR}"))
    cfg_model = _read_app_config(app_dir).get("model_path")
    if cfg_model:
        explicit.append((cfg_model, "app/app_config.json"))
    for p, src in explicit:
        pp = Path(p).expanduser()
        if not pp.is_absolute():
            pp = (app_dir / pp)
        if pp.is_file():
            return ModelSpec(str(pp), is_demo=pp.name.lower() == DEMO_MODEL_NAME, source=src, warnings=warnings)
        warnings.append(f"Model path from {src} does not exist: {p} - searching default locations instead.")

    dirs = [app_dir, app_dir / "models", app_dir.parent / "models", *[Path(d) for d in extra_dirs]]
    seen = set()
    for d in dirs:
        cand = (d / "best.pt")
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            return ModelSpec(str(cand), is_demo=False, source=f"found {cand}", warnings=warnings)

    # fallback: stock demo model. Prefer a local copy so we do not re-download.
    for d in [app_dir, app_dir.parent / "models", *[Path(d) for d in extra_dirs]]:
        cand = d / DEMO_MODEL_NAME
        if cand.is_file():
            return ModelSpec(str(cand), is_demo=True, source=f"fallback demo model {cand}", warnings=warnings)
    return ModelSpec(DEMO_MODEL_NAME, is_demo=True, source="fallback demo model (will be downloaded by ultralytics)",
                     warnings=warnings)


_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()


def load_model(spec: ModelSpec | str):
    """Load (and cache) a YOLO model. Raises ModelNotFoundError / ModelLoadError with a friendly message."""
    path = spec.path if isinstance(spec, ModelSpec) else str(spec)
    with _MODEL_LOCK:
        if path in _MODEL_CACHE:
            return _MODEL_CACHE[path]
        looks_like_path = any(sep in path for sep in ("/", "\\")) or Path(path).is_absolute()
        if looks_like_path and not Path(path).is_file():
            raise ModelNotFoundError(f"Model file not found: {path}")
        try:
            from ultralytics import YOLO
            model = YOLO(path)
        except FileNotFoundError as e:
            raise ModelNotFoundError(f"Model file not found: {path} ({e})") from e
        except Exception as e:  # corrupted weights, no internet for the stock download, wrong format ...
            raise ModelLoadError(f"Could not load the model '{path}': {type(e).__name__}: {e}") from e
        _MODEL_CACHE[path] = model
        return model


def model_class_names(model) -> dict[int, str]:
    """Class names always come from the loaded model (never hard-coded)."""
    names = model.names
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(n) for i, n in enumerate(names)}


def pick_device(requested: str | None = None) -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# --------------------------------------------------------------------------------------
# Image loading / validation
# --------------------------------------------------------------------------------------
def load_image(source, max_side: int = MAX_SIDE) -> tuple[Image.Image, list[str]]:
    """Accepts a file path, PIL image, numpy array or bytes. Returns (RGB PIL image, notes).
    Raises InvalidImageError with a user-facing message for every bad-input case."""
    notes: list[str] = []
    if source is None:
        raise InvalidImageError("No image was provided. Please upload a car photo first.")

    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise InvalidImageError(f"File not found: {path.name}")
        ext = path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(f"Unsupported file type '{ext or 'no extension'}'. "
                                    f"Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}.")
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb == 0:
            raise InvalidImageError("The file is empty (0 bytes).")
        if size_mb > MAX_FILE_MB:
            raise InvalidImageError(f"File is too large ({size_mb:.1f} MB). The limit is {MAX_FILE_MB} MB.")
        opener = path
    elif isinstance(source, (bytes, bytearray)):
        opener = io.BytesIO(source)
    elif isinstance(source, Image.Image):
        opener = None
    elif isinstance(source, np.ndarray):
        opener = None
        try:
            source = Image.fromarray(source)
        except Exception as e:
            raise InvalidImageError(f"Could not interpret the array as an image: {e}") from e
    else:
        raise InvalidImageError(f"Unsupported input type: {type(source).__name__}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # we apply our own limit below
            if opener is not None:
                with Image.open(opener) as probe:
                    probe.verify()  # catches truncated / corrupted files cheaply
                if isinstance(opener, io.BytesIO):
                    opener.seek(0)
                img = Image.open(opener)
            else:
                img = source
            w, h = img.size                    # header only - the pixels are not decoded yet
            if w * h > MAX_PIXELS:             # check BEFORE decoding so a huge image cannot eat the RAM
                raise InvalidImageError(f"Image is too large ({w}x{h} = {w * h / 1e6:.0f} MP). "
                                        f"Limit is {MAX_PIXELS / 1e6:.0f} MP.")
            img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        raise InvalidImageError("The file could not be read as an image - it is corrupted or not a real image "
                                f"({type(e).__name__}).") from e

    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise InvalidImageError(f"Image is too small ({w}x{h}). Minimum side is {MIN_SIDE}px.")

    img = ImageOps.exif_transpose(img)  # phones store rotation in EXIF
    if img.mode != "RGB":
        img = img.convert("RGB")  # RGBA / palette / grayscale -> RGB

    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = img.resize(new_size, Image.LANCZOS)
        notes.append(f"Large image ({w}x{h}) was downscaled to {new_size[0]}x{new_size[1]} before inference "
                     f"(limit {max_side}px on the longer side).")
    return img, notes


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------
@dataclass
class AnalysisResult:
    ok: bool
    message: str                                  # one-line status for the UI
    annotated: Image.Image | None = None
    detections: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DETECTION_COLUMNS))
    counts: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COUNT_COLUMNS))
    n_detections: int = 0
    inference_ms: float | None = None             # model.predict wall time (preprocess + model + NMS)
    total_ms: float | None = None                 # including image loading and drawing
    speed_breakdown: dict = field(default_factory=dict)   # ultralytics: preprocess / inference / postprocess (ms)
    image_size: tuple[int, int] | None = None     # (w, h) actually given to the model
    notes: list[str] = field(default_factory=list)
    is_demo: bool = False
    device: str = "cpu"
    error: str | None = None


# --------------------------------------------------------------------------------------
# Core analysis
# --------------------------------------------------------------------------------------
def _validate_params(conf: float, iou: float, imgsz: int) -> tuple[float, float, int]:
    try:
        conf, iou, imgsz = float(conf), float(iou), int(imgsz)
    except (TypeError, ValueError) as e:
        raise InvalidImageError(f"Invalid settings: {e}") from e
    if not 0.0 <= conf <= 1.0:
        raise InvalidImageError("Confidence threshold must be between 0 and 1.")
    if not 0.0 <= iou <= 1.0:
        raise InvalidImageError("IoU threshold must be between 0 and 1.")
    if not 32 <= imgsz <= 2048:
        raise InvalidImageError("Image size (imgsz) must be between 32 and 2048.")
    return max(conf, 0.001), iou, imgsz


def results_to_tables(result, names: dict[int, str], img_w: int, img_h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    boxes = result.boxes
    rows = []
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-confs)
        for rank, i in enumerate(order, start=1):
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            bw, bh = x2 - x1, y2 - y1
            rows.append({
                "#": rank, "class": names.get(int(clss[i]), str(clss[i])), "confidence": round(float(confs[i]), 3),
                "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2),
                "width_px": round(bw), "height_px": round(bh),
                "area_%_of_image": round(100.0 * bw * bh / (img_w * img_h), 2),
            })
    det = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
    if det.empty:
        counts = pd.DataFrame(columns=COUNT_COLUMNS)
    else:
        counts = (det.groupby("class")["confidence"].agg(count="count", mean_conf="mean", max_conf="max")
                  .reset_index().sort_values(["count", "max_conf"], ascending=False))
        counts["mean_conf"] = counts["mean_conf"].round(3)
        counts = counts[COUNT_COLUMNS].reset_index(drop=True)
    return det, counts


def analyze_image(source, conf: float | None = None, iou: float | None = None, imgsz: int | None = None,
                  model=None, spec: ModelSpec | None = None, device: str | None = None,
                  extra_model_dirs: Sequence[os.PathLike | str] = ()) -> AnalysisResult:
    """Full pipeline for one image. User errors never raise: they come back as AnalysisResult(ok=False, error=...).

    model/spec may be passed in (notebooks, tests); otherwise resolved + loaded lazily.
    """
    t_start = time.perf_counter()
    defaults = get_app_defaults()
    conf = defaults["conf"] if conf is None else conf
    iou = defaults["iou"] if iou is None else iou
    imgsz = defaults["imgsz"] if imgsz is None else imgsz

    try:
        conf, iou, imgsz = _validate_params(conf, iou, imgsz)
        img, notes = load_image(source)
        if spec is None:
            spec = resolve_model_path(extra_dirs=extra_model_dirs)
        notes = list(spec.warnings) + notes
        if model is None:
            model = load_model(spec)
    except AppError as e:
        return AnalysisResult(ok=False, message=f"Error: {e}", error=str(e),
                              is_demo=bool(spec and spec.is_demo))

    dev = pick_device(device)
    names = model_class_names(model)
    w, h = img.size
    try:
        t0 = time.perf_counter()
        # ultralytics treats a numpy array as BGR, so hand it BGR
        results = model.predict(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]), conf=conf, iou=iou,
                                imgsz=imgsz, device=dev, verbose=False)
        inference_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as e:  # CUDA OOM, device problems ...
        msg = f"Inference failed ({type(e).__name__}): {e}"
        if "out of memory" in str(e).lower():
            msg += " Try a smaller image size (imgsz)."
        return AnalysisResult(ok=False, message=f"Error: {msg}", error=msg, notes=notes,
                              is_demo=bool(spec and spec.is_demo), device=dev)

    res = results[0]
    det, counts = results_to_tables(res, names, w, h)
    annotated = Image.fromarray(res.plot()[:, :, ::-1])  # res.plot() is BGR -> RGB
    n = len(det)
    speed = {k: round(float(v), 1) for k, v in (res.speed or {}).items()}

    if n == 0:
        message = f"No damage detected at confidence >= {conf:.2f}. (Try lowering the threshold if you expect damage.)"
        if spec and spec.is_demo:
            message = f"No objects detected at confidence >= {conf:.2f} (demo model)."
    else:
        per_class = ", ".join(f"{r['class']} x{r['count']}" for _, r in counts.iterrows())
        message = f"{n} detection(s): {per_class}"
    return AnalysisResult(ok=True, message=message, annotated=annotated, detections=det, counts=counts,
                          n_detections=n, inference_ms=round(inference_ms, 1),
                          total_ms=round((time.perf_counter() - t_start) * 1000.0, 1),
                          speed_breakdown=speed, image_size=(w, h), notes=notes,
                          is_demo=bool(spec and spec.is_demo), device=dev)


# --------------------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------------------
def benchmark_model(model, images: Iterable, device: str = "cpu", conf: float = DEFAULT_CONF,
                    iou: float = DEFAULT_IOU, imgsz: int = DEFAULT_IMGSZ, warmup: int = 2, repeats: int = 1) -> dict:
    """Per-image latency (ms) of model.predict on a given device. The first `warmup` calls are discarded
    (CUDA init, cuDNN autotune, lazy allocations make the first calls slow)."""
    loaded = [load_image(i)[0] for i in images]
    if not loaded:
        raise ValueError("benchmark_model needs at least one image")
    arrays = [np.ascontiguousarray(np.asarray(im)[:, :, ::-1]) for im in loaded]
    for k in range(warmup):
        model.predict(arrays[k % len(arrays)], conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)
    times = []
    for _ in range(repeats):
        for arr in arrays:
            if device != "cpu":
                try:
                    import torch
                    torch.cuda.synchronize()
                except Exception:
                    pass
            t0 = time.perf_counter()
            model.predict(arr, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)
            if device != "cpu":
                try:
                    import torch
                    torch.cuda.synchronize()
                except Exception:
                    pass
            times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    return {"device": "cpu" if device == "cpu" else f"cuda:{device}", "imgsz": imgsz, "n_images": len(arrays),
            "n_runs": int(len(t)), "mean_ms": round(float(t.mean()), 1), "median_ms": round(float(np.median(t)), 1),
            "p95_ms": round(float(np.percentile(t, 95)), 1), "min_ms": round(float(t.min()), 1),
            "max_ms": round(float(t.max()), 1), "fps": round(1000.0 / float(t.mean()), 2)}


def warmup(spec: ModelSpec | None = None, device: str | None = None, imgsz: int = DEFAULT_IMGSZ) -> str:
    """Load the model and run one dummy prediction so the first real user does not pay the setup cost
    (predictor creation, layer fusing, lazy allocations). Never raises; returns a status string."""
    try:
        spec = spec or resolve_model_path()
        model = load_model(spec)
        model.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz=imgsz, device=pick_device(device),
                      verbose=False)
        return f"warm-up OK ({Path(spec.path).name})"
    except Exception as e:  # a missing model is reported per request in the UI; do not crash start-up
        return f"warm-up skipped: {type(e).__name__}: {e}"


def device_label(device: str) -> str:
    if device == "cpu":
        return "CPU"
    try:
        import torch
        return f"GPU ({torch.cuda.get_device_name(0)})"
    except Exception:
        return f"device {device}"
