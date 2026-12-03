"""sample.py — Hady: يبني عينة صغيرة (~200 صورة) من الداتا الأصلية بنفس شكل الـ archive، لاختبار الكود محليًا.

    python -X utf8 src/sample.py            # يبني _local/sample_archive/ (deterministic, seed 42)

الناتج (نفس structure الـ archive الحقيقي):
    _local/sample_archive/image/image/*.jpg              # من الـ train الأصلي
    _local/sample_archive/validation/validation/*.jpg    # من الـ validation الأصلي
    _local/sample_archive/0Train_via_annos.json          # records مقصوصة (نفس محتوى الأصل بالظبط للصور المختارة)
    _local/sample_archive/0Val_via_annos.json
    _local/sample_archive/_sample_info.json              # (مش جزء من الـ archive الأصلي) ليه كل صورة اتختارت

الاختيار بالترتيب (كل ده deterministic):
  1) duplicate groups: أعضاء كاملين لـ ~6 groups (exact/near) + أزواج borderline (Hamming 6..10) عشان نجرّب اللوجيك بتاعها
  2) edge cases من الداتا الحقيقية: صور فيها clip (<=5px) / manual-review (>5px) / region مرفوضة (len mismatch أو size<=0) لو موجودة
  3) class coverage: كل class من الـ 7 على الأقل في MIN_IMAGES_PER_CLASS صورة
  4) الباقي random بنسبة train/val الأصلية.
الداتا الأصلية بتتقرا فقط (copy للصور المختارة) — ما بتتعدلش.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_prep as dp  # noqa: E402
import dup_detect as dd  # noqa: E402
from common import load_config  # noqa: E402

MIN_IMAGES_PER_CLASS = 10
N_DUP_GROUPS = 6
N_BORDERLINE_PAIRS = 3
N_EDGE = {"clipped": 4, "review": 4, "invalid": 3}


def build_sample(cfg: dict, n: int | None = None, seed: int | None = None, log=print) -> Path:
    n = n or cfg.get("sample_size") or 200
    seed = seed if seed is not None else cfg["seed"]
    rng = np.random.default_rng(seed)
    src_root = dp.find_archive_root(cfg["paths"]["archive_dir"])
    if src_root is None:
        raise FileNotFoundError(f"الداتا الأصلية مش موجودة في {cfg['paths']['archive_dir']}")
    out = Path(cfg["paths"]["sample_archive_dir"])
    proj = Path(cfg["paths"]["project_root"]).resolve()
    if proj not in out.resolve().parents:
        raise ValueError("sample_archive_dir لازم يكون جوه المشروع (مش هنمسح حاجة بره)")
    if Path(src_root).resolve() == out.resolve() or out.resolve() in Path(src_root).resolve().parents:
        raise ValueError("sample dir لازم يكون مختلف عن الـ archive الأصلي")

    log(f"[sample] source = {src_root}")
    sources = dp.discover_sources(src_root)
    records_df, regions_df, _ = dp.load_annotations(sources)
    m = dp.match_records(sources, records_df)
    dp.check_classes(regions_df, cfg)
    cache = Path(cfg["paths"]["project_root"]) / "_local" / "full_scan" / "data_work" / "image_facts.csv"
    log(f"[sample] image facts (size+SHA256+pHash) — cache: {cache} (أول مرة بتاخد دقايق)")
    facts = dp.scan_images(m["matched_df"], cache_path=cache)
    clean = dp.clean_regions(regions_df, facts, cfg)
    dup = dd.build_duplicate_groups(facts, cfg["duplicates"]["phash_hamming_auto"], cfg["duplicates"]["phash_hamming_review_max"])

    key = lambda o, i: (o, i)  # noqa: E731
    origin_of = dict(zip(records_df["image"], records_df["origin"]))
    cls_by_img = regions_df.groupby("image")["class_src"].apply(set).to_dict()
    chosen: dict[str, str] = {}          # image -> reason

    def add(img: str, why: str) -> None:
        chosen.setdefault(img, why)

    # 1) duplicate groups (size 2..4)، نفضّل exact+near وواحد على الأقل عابر train/val لو موجود
    gs = dup["group_summary"]
    cand = gs[(gs["size"].between(2, 4))].sort_values("duplicate_group_id")
    cross = cand[cand["origins"] == "train+val"]
    picks = []
    if len(cross):
        picks.append(cross.iloc[int(rng.integers(len(cross)))])
    rest = cand[~cand["duplicate_group_id"].isin([p["duplicate_group_id"] for p in picks])]
    for i in rng.permutation(len(rest))[: max(0, N_DUP_GROUPS - len(picks))]:
        picks.append(rest.iloc[int(i)])
    for p in picks:
        for img in p["images"].split(";"):
            add(img, f"dup_group:{p['duplicate_group_id']}")
    bl = dup["borderline_df"]
    bl = bl[~bl["same_group_already"]].sort_values(["image_a", "image_b"])
    if len(bl):
        for i in rng.permutation(len(bl))[:N_BORDERLINE_PAIRS]:
            r = bl.iloc[int(i)]
            add(r["image_a"], f"borderline_pair(h={r['hamming']})")
            add(r["image_b"], f"borderline_pair(h={r['hamming']})")

    # 2) edge cases من الداتا الحقيقية
    edge_sets = {
        "clipped": sorted(set(clean["correction_log"]["image"])),
        "review": sorted(set(clean["manual_review"]["image"])),
        "invalid": sorted(set(clean["exclusion_log"].loc[~clean["exclusion_log"]["reason"].str.contains("overflow"), "image"])),
    }
    for kind, imgs in edge_sets.items():
        for i in rng.permutation(len(imgs))[: N_EDGE[kind]]:
            add(imgs[int(i)], f"edge:{kind}")

    # 3) class coverage — الأندر الأول
    freq = regions_df["class_src"].value_counts().sort_values()
    for cls in freq.index:
        have = sum(1 for im in chosen if cls in cls_by_img.get(im, set()))
        pool = sorted(im for im, cs in cls_by_img.items() if cls in cs and im not in chosen)
        need = max(0, MIN_IMAGES_PER_CLASS - have)
        for i in rng.permutation(len(pool))[:need]:
            add(pool[int(i)], f"class_coverage:{cls}")

    # 4) fill random بنسبة train/val الأصلية
    n_tr_all = int((records_df.origin == "train").sum())
    n_all = len(records_df)
    quota = {"train": round(n * n_tr_all / n_all)}
    quota["val"] = n - quota["train"]
    for origin in ("train", "val"):
        have = sum(1 for im in chosen if origin_of[im] == origin)
        pool = sorted(im for im in records_df.loc[records_df.origin == origin, "image"] if im not in chosen)
        need = max(0, quota[origin] - have)
        for i in rng.permutation(len(pool))[:need]:
            add(pool[int(i)], f"random_fill:{origin}")

    # --- كتابة العينة
    if out.exists():
        shutil.rmtree(out)
    path_of = {(r.origin, r.image): Path(r.path) for r in m["matched_df"].itertuples()}
    ann_out = {"train": {}, "val": {}}
    for s in sources:
        with open(s.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        recs = data if isinstance(data, dict) else {r["name"]: r for r in data}
        dest_dir = out / s.image_dir.relative_to(src_root)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for img in sorted(i for i in chosen if origin_of[i] == s.origin):
            shutil.copyfile(path_of[(s.origin, img)], dest_dir / img)
            ann_out[s.origin][img] = recs[img]
        (out / s.json_path.name).write_text(json.dumps(ann_out[s.origin], ensure_ascii=False), encoding="utf-8")
    info = {"seed": seed, "n_images": len(chosen), "source": str(src_root),
            "reasons": dict(sorted(chosen.items())),
            "counts_by_reason": pd.Series([r.split(":")[0].split("(")[0] for r in chosen.values()]).value_counts().to_dict()}
    (out / "_sample_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    reg = regions_df[regions_df["image"].isin(chosen)]
    log(f"[sample] wrote {len(chosen)} images -> {out}")
    log(f"[sample] by origin: {pd.Series([origin_of[i] for i in chosen]).value_counts().to_dict()}")
    log(f"[sample] regions: {len(reg)} ; by class: {reg['class_src'].value_counts().to_dict()}")
    log(f"[sample] selection reasons: {info['counts_by_reason']}")
    return out


if __name__ == "__main__":
    os.environ.setdefault("TQDM_DISABLE", "1")
    build_sample(load_config("local"))
