"""test_app.py - tests for app/inference.py (no UI needed).

    python -X utf8 app/test_app.py            # plain runner, prints PASS/FAIL per test
    python -m pytest app/test_app.py -q       # if pytest is installed

Uses the stock yolo11n.pt (demo model) - these tests check the plumbing and error paths, not accuracy.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inference as inf  # noqa: E402

VAL_DIR = Path(os.environ.get("CAR_VAL_DIR", r"D:/رواد/T c 1/archive/validation/validation"))
EXTRA_DIRS = [HERE.parent / "_local" / "models"]
TMP = Path(tempfile.mkdtemp(prefix="app_tests_"))


def _spec():
    return inf.resolve_model_path(extra_dirs=EXTRA_DIRS, env={})


def _real_images(n=3):
    imgs = sorted(VAL_DIR.glob("*.jpg"))[:n]
    if imgs:
        return imgs
    out = []
    for i in range(n):  # fallback: synthetic images so the tests still run elsewhere
        p = TMP / f"synthetic_{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (480, 640, 3), dtype=np.uint8)).save(p)
        out.append(p)
    return out


def test_resolve_falls_back_to_demo():
    empty = TMP / "empty_dir"
    empty.mkdir(exist_ok=True)
    spec = inf.resolve_model_path(extra_dirs=[empty], env={}, app_dir=empty)  # no best.pt anywhere
    assert spec.is_demo and spec.path.endswith("yolo11n.pt")


def test_resolve_env_var_and_missing_env_var():
    fake = TMP / "best.pt"
    fake.write_bytes(b"x")
    spec = inf.resolve_model_path(env={inf.ENV_MODEL_VAR: str(fake)}, app_dir=TMP)
    assert spec.path == str(fake) and not spec.is_demo
    spec = inf.resolve_model_path(env={inf.ENV_MODEL_VAR: str(TMP / "nope.pt")}, app_dir=TMP / "empty")
    assert spec.is_demo and any("does not exist" in w for w in spec.warnings)


def test_missing_model_file_error():
    try:
        inf.load_model(str(TMP / "does_not_exist" / "best.pt"))
        raise AssertionError("expected ModelNotFoundError")
    except inf.ModelNotFoundError as e:
        assert "not found" in str(e)
    res = inf.analyze_image(_real_images(1)[0], spec=inf.ModelSpec(str(TMP / "x" / "best.pt"), False, "test"))
    assert not res.ok and "not found" in res.error


def test_corrupted_weights_error():
    bad = TMP / "corrupt.pt"
    bad.write_bytes(b"this is not a torch checkpoint")
    try:
        inf.load_model(str(bad))
        raise AssertionError("expected ModelLoadError")
    except inf.ModelLoadError as e:
        assert "Could not load" in str(e)


def test_three_real_images():
    spec = _spec()
    model = inf.load_model(spec)
    for p in _real_images(3):
        r = inf.analyze_image(p, model=model, spec=spec)
        assert r.ok, r.error
        assert r.annotated is not None and r.inference_ms > 0
        assert list(r.detections.columns) == inf.DETECTION_COLUMNS
        assert r.n_detections == len(r.detections) == int(r.counts["count"].sum() if len(r.counts) else 0)
        print(f"   {p.name}: {r.message} | {r.inference_ms} ms")


def test_class_names_from_model():
    names = inf.model_class_names(inf.load_model(_spec()))
    # stock COCO demo model (80 classes) OR a trained damage model (7 classes: smoke best.pt in _local/models
    # is picked up by the resolver once Omar's smoke run exists — fixed by coordinator, was a test-order assumption)
    assert (len(names) == 80 and names[2] == "car") or (len(names) == 7 and names[2] == "dent")


def test_wrong_file_type():
    p = TMP / "notes.txt"
    p.write_text("hello")
    r = inf.analyze_image(p, spec=_spec())
    assert not r.ok and "Unsupported file type" in r.error
    p2 = TMP / "doc.pdf"
    p2.write_bytes(b"%PDF-1.4")
    assert "Unsupported file type" in inf.analyze_image(p2, spec=_spec()).error


def test_corrupted_image():
    p = TMP / "broken.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0 this is not really a jpeg")
    r = inf.analyze_image(p, spec=_spec())
    assert not r.ok and "corrupted" in r.error
    good = _real_images(1)[0].read_bytes()
    trunc = TMP / "truncated.jpg"
    trunc.write_bytes(good[: len(good) // 3])
    r = inf.analyze_image(trunc, spec=_spec())
    print("   truncated jpeg ->", r.message)
    assert not r.ok  # truncated files must be rejected, not crash
    empty = TMP / "empty.png"
    empty.write_bytes(b"")
    assert "empty" in inf.analyze_image(empty, spec=_spec()).error


def test_no_image_and_missing_file():
    assert "No image" in inf.analyze_image(None, spec=_spec()).error
    assert "not found" in inf.analyze_image(TMP / "ghost.jpg", spec=_spec()).error


def test_huge_dimensions_downscaled():
    p = TMP / "huge.png"
    Image.fromarray(np.zeros((3000, 5000, 3), dtype=np.uint8)).save(p)  # 15 MP, still allowed
    r = inf.analyze_image(p, spec=_spec())
    assert r.ok and max(r.image_size) == inf.MAX_SIDE and any("downscaled" in n for n in r.notes)


def test_too_many_pixels_and_too_big_file():
    p = TMP / "bomb.png"
    Image.new("L", (12000, 9000), 0).save(p)  # 108 MP of zeros compresses to a tiny file
    r = inf.analyze_image(p, spec=_spec())
    assert not r.ok and "too large" in r.error
    big = TMP / "big.jpg"
    with open(big, "wb") as f:
        f.truncate((inf.MAX_FILE_MB + 1) * 1024 * 1024)
    r = inf.analyze_image(big, spec=_spec())
    assert not r.ok and "too large" in r.error


def test_tiny_image_rejected():
    p = TMP / "tiny.png"
    Image.new("RGB", (10, 10)).save(p)
    assert "too small" in inf.analyze_image(p, spec=_spec()).error


def test_no_detections_message():
    p = TMP / "blank.png"
    Image.new("RGB", (640, 480), (255, 255, 255)).save(p)
    r = inf.analyze_image(p, conf=0.9, spec=_spec())
    assert r.ok and r.n_detections == 0 and r.detections.empty and "No " in r.message
    print("   ", r.message)


def test_png_rgba_and_grayscale_and_exif():
    for mode, name in (("RGBA", "rgba.png"), ("L", "gray.png"), ("P", "pal.png")):
        p = TMP / name
        Image.new(mode, (300, 200)).save(p)
        assert inf.analyze_image(p, spec=_spec()).ok, name


def test_bad_params():
    img = _real_images(1)[0]
    assert "Confidence" in inf.analyze_image(img, conf=1.5, spec=_spec()).error
    assert "IoU" in inf.analyze_image(img, iou=-1, spec=_spec()).error
    assert "imgsz" in inf.analyze_image(img, imgsz=5, spec=_spec()).error


def test_threshold_monotonic():
    spec = _spec()
    model = inf.load_model(spec)
    img = _real_images(1)[0]
    lo = inf.analyze_image(img, conf=0.05, model=model, spec=spec).n_detections
    hi = inf.analyze_image(img, conf=0.6, model=model, spec=spec).n_detections
    assert lo >= hi


def test_benchmark_runs():
    model = inf.load_model(_spec())
    b = inf.benchmark_model(model, _real_images(2), device="cpu", warmup=1, repeats=1)
    assert b["n_runs"] == 2 and b["mean_ms"] > 0


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
