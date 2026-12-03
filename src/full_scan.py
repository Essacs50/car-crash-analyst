"""full_scan.py — Hady: فحص محلي كامل للداتا الأصلية (قراءة فقط من الـ archive).

    python -X utf8 src/full_scan.py            # scan فقط (من غير نسخ صور) -> _local/full_scan/
    python -X utf8 src/full_scan.py --export   # + export حقيقي + validation + zip -> _local/full_dataset_check/ (منفصل عن _local/dataset)

بيشغّل كل الـ pipeline (inventory -> classes -> sizes+hashes -> cleaning -> duplicates + borderline review -> pool + quarantine -> split)
وبيكتب summary.md/json. الأرقام دي "full local" (مش Colab). الـ archive الأصلي بيتقرا بس؛ الـ quarantine = COPY.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_prep as dp  # noqa: E402
import pipeline as pl  # noqa: E402
from common import class_names, load_config  # noqa: E402


def _md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def main(export: bool = False) -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")  # مفيش progress bars في الـ log
    t0 = time.time()
    cfg = load_config("local")
    proj = cfg["paths"]["project_root"]
    out = proj / "_local" / ("full_dataset_check" if export else "full_scan")
    data_work, reports = out / "data_work", out / "reports"
    cfg["paths"].update({"dataset_dir": out / "dataset", "dataset_zip": out / "dataset.zip", "data_work": data_work,
                         "quarantine_dir": data_work / "quarantine", "reports": reports, "docs": out / "docs"})
    # كاش الـ hashes من الـ scan الأول (بيتتحقق منه بالـ path + file_size) — بيوفّر ~7 دقايق
    cache_src = proj / "_local" / "full_scan" / "data_work" / "image_facts.csv"
    if export and cache_src.is_file() and not (data_work / "image_facts.csv").is_file():
        data_work.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache_src, data_work / "image_facts.csv")
    root = dp.find_archive_root(cfg["paths"]["archive_dir"])
    print("archive root:", root, "| out:", out)
    res = pl.run_all(cfg, root, data_work=data_work, reports=reports, export=export)
    inv, clean, dup, spl = res["inv"], res["clean"], res["dup"], res["split"]
    facts = clean["facts"]
    names = class_names(cfg)

    known = {"train_images": 11621, "val_images": 2324, "total_images": 13945, "total_regions": 36081, "classes": 7}
    got = {
        "train_images": int(inv["inventory_df"].query("origin=='train'")["images_on_disk"].iloc[0]),
        "val_images": int(inv["inventory_df"].query("origin=='val'")["images_on_disk"].iloc[0]),
        "total_images": int(inv["inventory_df"].iloc[-1]["images_on_disk"]),
        "total_regions": int(inv["inventory_df"].iloc[-1]["regions"]),
        "classes": int(inv["regions_df"]["class_src"].nunique()),
    }
    rev, excl = clean["manual_review"], clean["exclusion_log"]
    qm, br_ = spl["quarantine_manifest"], dup["borderline_review"]
    boxes = spl["boxes_pool"]
    man = spl["manifest"]
    per_img = boxes.groupby("image").size().reindex(man["image"], fill_value=0)
    summary = {
        "mode": "full local export" if export else "full local annotation scan",
        "elapsed_sec": round(time.time() - t0, 1),
        "known_vs_found": {k: {"expected": known[k], "found": got[k]} for k in known},
        "records_without_images": int(len(inv["records_no_image"])),
        "images_without_records": int(len(inv["images_no_record"])),
        "facts": clean["facts_summary"],
        "regions_total": int(len(inv["regions_df"])),
        "boxes_valid_before_pool_filter": int(len(clean["boxes_clean"])),
        "clipped_(<=5px)": int(len(clean["correction_log"])),
        "manual_review_regions_(>5px)": int(len(rev)),
        "manual_review_images": int(rev["image"].nunique()) if len(rev) else 0,
        "region_exclusions_by_code": excl["reason"].map(dp.reason_code).value_counts().to_dict(),
        "pool_decisions": spl["decisions_df"]["decision"].value_counts().to_dict(),
        "quarantined_images_by_reason": qm.groupby("reason_code").size().to_dict(),
        "quarantine_all_copies_size_verified": bool(qm["size_ok"].all()),
        "duplicates_before_borderline_merge": dup["stats_before_review"],
        "duplicates_after_borderline_merge": dup["stats"],
        "borderline_verdicts": br_["verdict"].value_counts().to_dict(),
        "borderline_auto_vs_final": pd.crosstab(br_["auto_verdict"], br_["verdict"]).to_dict(),
        "final_dataset": {"images": int(len(man)), "boxes": int(len(boxes)), "objects_per_image_mean": round(float(per_img.mean()), 3),
                          "objects_per_image_median": float(per_img.median()), "objects_per_image_max": int(per_img.max()),
                          "background_images": int((per_img == 0).sum())},
        "split_sizes": spl["split_report"]["sizes"].to_dict("records"),
        "split_summary": spl["split_report"]["summary"],
        "group_leaks": int(len(spl["group_leaks"])),
    }
    if export:
        v = res["validation"]
        summary["validation"] = {"all_checks_pass": bool((v["status"] != "FAIL").all()), "n_pass": int((v["status"] == "PASS").sum()),
                                 "n_fail": int((v["status"] == "FAIL").sum())}
        summary["zip"] = {k: str(x) for k, x in res["zip"].items()}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    sizes = facts.groupby(["width", "height"]).size().sort_values(ascending=False).head(10).rename("images").reset_index()
    cls_final = boxes.groupby("class_name").size().reindex([names[i] for i in sorted(names)]).rename("instances").reset_index()
    cls_final["%"] = (cls_final["instances"] / cls_final["instances"].sum() * 100).round(2)
    md = [f"# {summary['mode'].capitalize()} (NOT the Colab run)", "", f"elapsed: {summary['elapsed_sec']}s", "",
          "## inventory", _md(inv["inventory_df"]), "", "## classes (source names) by origin", _md(inv["class_counts_df"]), "",
          "## top image sizes", _md(sizes), "", "## quarantine (copies; archive untouched)", _md(qm.groupby("reason_code").size().rename("images").reset_index()), "",
          "## borderline review verdicts", _md(br_.groupby(["hamming", "verdict"]).size().rename("pairs").reset_index()), "",
          "## duplicate stats after borderline merge", "```json", json.dumps({k: v for k, v in dup["stats"].items()}, indent=1), "```", "",
          "## final dataset: instances per class", _md(cls_final), "", "## split sizes", _md(spl["split_report"]["sizes"]), "",
          "## instances per class per split", _md(spl["split_report"]["instances"]), "",
          "## instances % per class per split", _md(spl["split_report"]["instances_pct"]), "",
          "## images-with-class % per split", _md(spl["split_report"]["images_with_class_pct"]), ""]
    if export:
        md += ["## validation of EXPORTED files", _md(res["validation"]), "", f"zip: {summary['zip']}", ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    if export:  # حدّث _local/full_scan/summary.md كمان (طلب الـ coordinator) — بنفس المحتوى
        (proj / "_local" / "full_scan" / "summary.md").write_text("\n".join(md), encoding="utf-8")
        (proj / "_local" / "full_scan" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main(export="--export" in sys.argv)
