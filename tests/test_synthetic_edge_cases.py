"""Synthetic edge-case test (Hady). بيبني archive صغير مصطنع (في temp dir) فيه كل الحالات الغريبة اللي الداتا الحقيقية
ممكن متحتويش عليها، ويتأكد إن الـ pipeline بيتصرف صح:  clip / manual review / invalid / background / orphans / duplicates / unknown class.

    python -X utf8 tests/test_synthetic_edge_cases.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TQDM_DISABLE", "1")
import data_prep as dp  # noqa: E402
import pipeline as pl  # noqa: E402
from common import load_config  # noqa: E402


def _img(path: Path, w: int, h: int, seed: int, noise_from: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # صورة بنمط low-frequency مميز لكل seed (عشان pHash يفرّق بين الصور)
    base = rng.integers(0, 255, size=(4, 4, 3)).astype(np.uint8)
    arr = np.kron(base, np.ones((h // 4 + 1, w // 4 + 1, 1), np.uint8))[:h, :w] if noise_from is None else noise_from
    Image.fromarray(arr).save(path, quality=95)
    return arr


def rect(x0, y0, x1, y1):
    return {"all_x": [x0, x1, x1, x0], "all_y": [y0, y0, y1, y1]}


def build(tmp: Path) -> Path:
    arc = tmp / "archive"
    (arc / "image" / "image").mkdir(parents=True)
    (arc / "validation" / "validation").mkdir(parents=True)
    train, val = {}, {}
    # 30 صورة عادية مختلفة (3 splits محتاجين عدد)
    for k in range(30):
        n = f"n{k:02d}.jpg"
        _img(arc / "image" / "image" / n, 120 + 3 * k, 90, seed=k + 100)
        cls = ["rach", "mop_lom", "tray_son", "thung", "vo_kinh", "be_den", "mat_bo_phan"][k % 7]
        train[n] = {"name": n, "regions": [{**rect(10, 10, 60, 50), "class": cls}]}
    # edge cases (100x80)
    _img(arc / "image" / "image" / "edge.jpg", 100, 80, seed=1)
    train["edge.jpg"] = {"name": "edge.jpg", "regions": [
        {**rect(10, 10, 50, 50), "class": "rach"},            # r0 ok
        {**rect(-3, 5, 40, 40), "class": "mop_lom"},          # r1 clip (3px left)
        {**rect(20, 20, 107, 60), "class": "thung"},          # r2 clip right 7px? -> 7 > 5 => review
        {"all_x": [1, 2, 3], "all_y": [1, 2], "class": "rach"},   # r3 len mismatch
        {**rect(30, 30, 30, 60), "class": "rach"},            # r4 zero width
        {**rect(5, 5, 100, 80), "class": "vo_kinh"},          # r5 exactly at border => ok
    ]}
    _img(arc / "image" / "image" / "bg.jpg", 100, 80, seed=2)
    train["bg.jpg"] = {"name": "bg.jpg", "regions": []}                       # background
    _img(arc / "image" / "image" / "allbad.jpg", 100, 80, seed=3)
    train["allbad.jpg"] = {"name": "allbad.jpg", "regions": [{**rect(0, 0, 20, 30), "class": "rach"}, {**rect(30, 30, 30, 30), "class": "rach"}]}
    train["allbad.jpg"]["regions"][0] = {**rect(-20, 0, 20, 30), "class": "rach"}   # review
    # duplicates: exact copy + re-saved near-dup, عبر train/val
    arr = _img(arc / "image" / "image" / "dupA.jpg", 128, 96, seed=7)
    train["dupA.jpg"] = {"name": "dupA.jpg", "regions": [{**rect(5, 5, 50, 50), "class": "rach"}]}
    (arc / "validation" / "validation" / "dupB.jpg").write_bytes((arc / "image" / "image" / "dupA.jpg").read_bytes())
    val["dupB.jpg"] = {"name": "dupB.jpg", "regions": [{**rect(5, 5, 50, 50), "class": "rach"}]}
    Image.fromarray(arr).save(arc / "validation" / "validation" / "dupC.jpg", quality=60)
    val["dupC.jpg"] = {"name": "dupC.jpg", "regions": [{**rect(6, 6, 50, 50), "class": "rach"}]}
    # orphans
    _img(arc / "image" / "image" / "orphan_img.jpg", 100, 80, seed=9)       # بدون record
    train["no_file.jpg"] = {"name": "no_file.jpg", "regions": [{**rect(1, 1, 5, 5), "class": "rach"}]}  # record بدون صورة
    for n in range(8):
        v = f"v{n}.jpg"
        _img(arc / "validation" / "validation" / v, 140, 100, seed=300 + n)
        val[v] = {"name": v, "regions": [{**rect(10, 10, 70, 60), "class": "mop_lom"}]}
    (arc / "0Train_via_annos.json").write_text(json.dumps(train), encoding="utf-8")
    (arc / "0Val_via_annos.json").write_text(json.dumps(val), encoding="utf-8")
    return arc


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        arc = build(tmp)
        cfg = load_config("local")
        for k, v in {"dataset_dir": tmp / "ds", "dataset_zip": tmp / "ds.zip", "data_work": tmp / "dw", "reports": tmp / "rep", "quarantine_dir": tmp / "dw" / "quarantine"}.items():
            cfg["paths"][k] = v
        res = pl.run_all(cfg, arc, export=True)
        inv, clean, spl = res["inv"], res["clean"], res["split"]
        # --- matching
        assert inv["records_no_image"]["image"].tolist() == ["no_file.jpg"], inv["records_no_image"]
        assert inv["images_no_record"]["image"].tolist() == ["orphan_img.jpg"], inv["images_no_record"]
        # --- cleaning
        cl = clean["correction_log"]
        assert cl["image"].tolist() == ["edge.jpg"] and cl["region_idx"].tolist() == [1], cl
        mr = clean["manual_review"]
        assert set(zip(mr.image, mr.region_idx)) == {("edge.jpg", 2), ("allbad.jpg", 0)}, mr
        assert all((Path(cfg["paths"]["reports"]).parent / p).is_file() for p in mr["overlay_path"]), "overlay missing"
        ex = clean["exclusion_log"]
        reasons = dict(zip(zip(ex.image, ex.region_idx), ex.reason))
        assert "len(all_x) != len(all_y)" in reasons[("edge.jpg", 3)]
        assert "zero_or_negative" in reasons[("edge.jpg", 4)]
        kept_edge = clean["boxes_clean"].query("image=='edge.jpg'")["region_idx"].tolist()
        assert kept_edge == [0, 1, 5], kept_edge                     # r5 على الحد بالظبط = مقبول
        # --- pool decisions
        dec = spl["decisions_df"].set_index("image")["decision"]
        assert dec["bg.jpg"] == "keep_background"
        assert dec["allbad.jpg"] == "exclude"
        assert dec["edge.jpg"] == "exclude"       # فيه region في manual_review => الصورة كلها محجوزة (partial_image_policy)
        assert dec["orphan_img.jpg"] == "exclude" and dec["no_file.jpg"] == "exclude"
        # --- quarantine: COPY بس، والأصل لسه موجود
        q = spl["quarantine_manifest"].set_index("image")
        assert q.loc["edge.jpg", "reason_code"] == "manual_review_box" and "region(s) 2" in q.loc["edge.jpg", "reason"], q
        assert q.loc["allbad.jpg", "reason_code"] == "manual_review_box" and "orphan_img.jpg" in q.index
        assert q["size_ok"].all() and all(Path(x).is_file() for x in q["quarantine_path"])
        assert (arc / "image" / "image" / "edge.jpg").is_file()
        el = spl["exclusion_log_full"]
        assert (el.loc[el.image == "edge.jpg", "quarantine_path"] != "").all()
        # --- duplicates: dupA + dupB (exact) + dupC (near) في نفس الـ group وفي split واحد
        g = res["dup"]["groups_df"].set_index("image")["duplicate_group_id"]
        assert g["dupA.jpg"] == g["dupB.jpg"] == g["dupC.jpg"], g[["dupA.jpg", "dupB.jpg", "dupC.jpg"]]
        m = spl["manifest"].set_index("image")["split"]
        assert m["dupA.jpg"] == m["dupB.jpg"] == m["dupC.jpg"]
        assert len(spl["group_leaks"]) == 0
        # --- validation على الـ exported files
        v = res["validation"]
        assert (v["status"] != "FAIL").all(), v[v.status == "FAIL"]
        # background => ملف label فاضي
        bg_lbl = list((Path(cfg["paths"]["dataset_dir"]) / "labels").rglob("bg.txt"))
        assert len(bg_lbl) == 1 and bg_lbl[0].read_text() == ""
        # --- unknown class => STOP
        raw = json.loads((arc / "0Train_via_annos.json").read_text())
        raw["n00.jpg"]["regions"][0]["class"] = "Rach"          # spelling variant
        (arc / "0Train_via_annos.json").write_text(json.dumps(raw), encoding="utf-8")
        try:
            pl.step_inventory(arc, cfg, tmp / "dw2")
        except dp.UnknownClassError as e:
            assert "'Rach'" in str(e)
        else:
            raise AssertionError("UnknownClassError لم يظهر")
        # --- corrupt export => validation يفشل
        some = next((Path(cfg["paths"]["dataset_dir"]) / "images" / "train").iterdir())
        some.write_bytes(b"not a jpeg")
        v2 = pl.step_validate(cfg, tmp / "dw")
        assert (v2["status"] == "FAIL").any() and "opens" in v2[v2.status == "FAIL"]["check"].iloc[0]
    print("ALL SYNTHETIC EDGE-CASE TESTS PASSED")


if __name__ == "__main__":
    main()
