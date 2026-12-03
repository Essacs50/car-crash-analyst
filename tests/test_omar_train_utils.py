"""Unit tests (من غير تدريب فعلي) لـ src/train_utils.py — Omar.
تشغيل:  python -X utf8 tests/test_omar_train_utils.py     (أو pytest)
بتغطي: التشخيص على منحنيات synthetic، select_best (val فقط، يتجاهل test والـ SMOKE)، Repeat Factor Sampling، وفحص أسماء الـ hyperparameters."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_utils as tu  # noqa: E402


def _write_results(path: Path, train_loss, val_loss, m5095, m50=None):
    n = len(train_loss)
    df = pd.DataFrame({
        "epoch": range(1, n + 1),
        "train/box_loss": train_loss, "train/cls_loss": train_loss, "train/dfl_loss": train_loss,
        "val/box_loss": val_loss, "val/cls_loss": val_loss, "val/dfl_loss": val_loss,
        "metrics/precision(B)": m5095, "metrics/recall(B)": m5095,
        "metrics/mAP50(B)": m50 if m50 is not None else m5095, "metrics/mAP50-95(B)": m5095})
    df.to_csv(path, index=False)
    return path


def test_diagnosis_overfitting(tmp):
    n = 30
    tr = np.linspace(2.0, 0.6, n)
    va = np.concatenate([np.linspace(2.0, 1.0, 15), np.linspace(1.0, 1.4, 15)])   # يوصل 1.0 عند epoch 15 ثم يطلع 40%
    mp = np.concatenate([np.linspace(0.1, 0.5, 15), np.linspace(0.5, 0.44, 15)])
    d = tu.diagnose_training(_write_results(tmp / "over.csv", tr, va, mp), 50, 10)
    assert d["flags"]["overfitting_signal"], d["text"]
    assert "overfitting" in d["text"]


def test_diagnosis_still_learning(tmp):
    n = 20
    d = tu.diagnose_training(_write_results(tmp / "under.csv", np.linspace(3, 1.2, n), np.linspace(3, 1.3, n), np.linspace(0.05, 0.45, n)), 20, 10)
    assert not d["flags"]["overfitting_signal"] and d["flags"]["still_improving"], d["text"]


def test_diagnosis_plateau(tmp):
    n = 40
    mp = np.concatenate([np.linspace(0.1, 0.5, 20), np.full(20, 0.5)])
    d = tu.diagnose_training(_write_results(tmp / "plat.csv", np.linspace(2, 0.8, n), np.linspace(2, 1.0, n), mp), 50, 10)
    assert d["flags"].get("plateau"), d["text"]
    assert "early stopping" in d["text"]  # best epoch 20 (أول max) + patience 10 <= 40 epochs من 50 مخطط


def test_diagnosis_too_short(tmp):
    d = tu.diagnose_training(_write_results(tmp / "short.csv", [2, 1.9], [2, 1.9], [0.01, 0.02]))
    assert d["flags"].get("too_short")


def _fake_cfg(tmp):
    return {"paths": {"reports": tmp / "reports", "models": tmp / "models", "runs": tmp / "runs", "data_work": tmp / "dw", "dataset_dir": tmp / "ds"},
            "mode": "local", "class_names": {i: {"final": f"c{i}"} for i in range(3)}}


def test_select_best_val_only(tmp):
    cfg = _fake_cfg(tmp)
    w = {}
    for n in ("a", "b", "smoke"):
        p = tmp / f"{n}.pt"
        p.write_bytes(n.encode())
        w[n] = p
    # b أحسن val؛ a أحسن test (مفروض يتجاهل)؛ smoke أحسن val بس متعلّم SMOKE
    tu.record_experiment(cfg, "a", val_map50_95=0.40, val_map50=0.6, val_recall=0.5, test_map50_95=0.99, weights_path=str(w["a"]), notes="")
    tu.record_experiment(cfg, "b", val_map50_95=0.45, val_map50=0.65, val_recall=0.5, test_map50_95=0.10, weights_path=str(w["b"]), notes="")
    tu.record_experiment(cfg, "smk", val_map50_95=0.90, val_map50=0.9, val_recall=0.9, weights_path=str(w["smoke"]), notes="SMOKE x")
    r = tu.select_best(cfg)
    assert r["selected"]["selected_run"] == "b"
    assert (tmp / "models" / "best.pt").read_bytes() == b"b"
    assert tu.select_best(cfg, include_smoke=True)["selected"]["selected_run"] == "smk"
    try:
        tu.select_best(cfg, metric="test_map50_95")
        raise AssertionError("كان لازم يرفض test")
    except ValueError:
        pass


def test_rfs(tmp):
    cfg = _fake_cfg(tmp)
    ds = tmp / "ds"
    for sp in ("train", "val"):
        (ds / "images" / sp).mkdir(parents=True)
        (ds / "labels" / sp).mkdir(parents=True)
    # 10 صور train: class0 في 9 صور (شائع)، class1 في صورة واحدة (نادر)، class2 مفيش
    for i in range(10):
        (ds / "images" / "train" / f"i{i}.jpg").write_bytes(b"x")
        rows = ["0 0.5 0.5 0.1 0.1"] + (["1 0.5 0.5 0.1 0.1"] if i == 0 else [])
        if i == 9:
            rows = []
        (ds / "labels" / "train" / f"i{i}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    (ds / "images" / "val" / "v.jpg").write_bytes(b"x")
    (ds / "labels" / "val" / "v.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    t = tu.repeat_factor_table(cfg, "train", threshold=0.5, max_repeat=3.0, dataset_dir=ds)
    assert math.isclose(t["f_c"][1], 0.1) and t["r_c"][0] == 1.0
    assert math.isclose(t["r_c"][1], math.sqrt(0.5 / 0.1))          # ~2.236
    assert math.isclose(t["r_img"]["i0"], math.sqrt(5)) and t["r_img"]["i1"] == 1.0
    r = tu.build_rfs_dataset(cfg, threshold=0.5, max_repeat=3.0, out_dir=tmp / "rfs", dataset_dir=ds)
    lines = r["train_txt"].read_text().split()
    c = pd.Series(lines).value_counts()
    assert c[(ds / "images" / "train" / "i0.jpg").resolve().as_posix()] in (2, 3)   # stochastic rounding of 2.236
    assert c[(ds / "images" / "train" / "i1.jpg").resolve().as_posix()] == 1
    assert (ds / "images" / "train" / "i9.jpg").resolve().as_posix() in c            # background بيفضل
    y = tu.yaml.safe_load(r["data_yaml"].read_text())
    assert y["val"] == "images/val" and "test" not in y                              # val ما اتغيرش، مفيش test dir
    r2 = tu.build_rfs_dataset(cfg, threshold=0.5, max_repeat=3.0, out_dir=tmp / "rfs2", dataset_dir=ds)
    assert r2["train_txt"].read_text() == r["train_txt"].read_text()                 # deterministic (seed)


def test_bad_hyp_name(tmp):
    cfg = _fake_cfg(tmp)
    for kw in ({"mosiac": 1.0}, {"data": "x"}, {"project": "x"}):
        try:
            tu.train_run(cfg, "x", **kw)
            raise AssertionError("كان لازم يرفض")
        except (ValueError, TypeError):
            pass


def test_experiments_fallback_roundtrip(tmp):
    """الـ fallback المحلي (لو experiments.py بتاع Essa مش موجود) لازم يكتب/يقرا نفس الـ schema ويعمل upsert بالـ run_name."""
    cfg = _fake_cfg(tmp)
    tu._fallback_upsert(cfg, "r1", model="yolo11n.pt", imgsz=320, notes="x")
    tu._fallback_upsert(cfg, "r1", val_map50_95=0.5)          # update نفس الصف
    tu._fallback_upsert(cfg, "r2", imgsz=640)
    df = tu._fallback_read(cfg)
    assert list(df.columns) == tu.EXPERIMENT_COLUMNS and len(df) == 2
    assert df.loc[df.run_name == "r1", "val_map50_95"].iloc[0] == 0.5 and df.loc[df.run_name == "r1", "model"].iloc[0] == "yolo11n.pt"
    try:
        tu._fallback_upsert(cfg, "r3", bogus=1)
        raise AssertionError("كان لازم يرفض عمود مش في الـ schema")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        with tempfile.TemporaryDirectory() as d:
            t(Path(d))
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
