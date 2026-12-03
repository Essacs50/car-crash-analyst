"""pipeline.py — Hady: step functions اللي الـ notebook بينادي عليها خلية خلية (و full_scan.py / الاختبارات بينادوا run_all).

كل step بيكتب ملفاته على disk (CSV) وبيرجّع dict بالنتايج عشان الـ notebook يعرضها ويعمل log_result.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import borderline_review as br
import data_prep as dp
import dup_detect as dd
import export_dataset as ex
import split as sp
import validate_export as ve
from common import class_names, ensure_dir

LOG_COLS = ["image", "origin", "region_idx", "class_id", "class_name", "old_coords", "new_coords", "reason"]


def _csv(df: pd.DataFrame, path: Path) -> Path:
    ensure_dir(path.parent)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def step_inventory(root, cfg: dict, data_work) -> dict:
    """Tasks 1+2: inventory + parse + match + class check (STRICT)."""
    data_work = ensure_dir(data_work)
    inv = dp.inventory(root, cfg)
    _csv(inv["inventory_df"], data_work / "inventory.csv")
    _csv(inv["class_counts_df"], data_work / "class_counts_by_origin.csv")
    _csv(inv["records_no_image"], data_work / "records_without_images.csv")
    _csv(inv["images_no_record"], data_work / "images_without_records.csv")
    inv["class_check_df"] = dp.check_classes(inv["regions_df"], cfg)     # raises UnknownClassError لو فيه حاجة غريبة
    dp.write_class_mapping(cfg, data_work / "class_mapping.json")
    return inv


def step_scan_and_clean(inv: dict, cfg: dict, data_work, reports, make_overlays: bool = True) -> dict:
    """Task 3: image facts (real size/EXIF/hashes) + cleaning rules + overlays + logs."""
    data_work, reports = ensure_dir(data_work), ensure_dir(reports)
    facts = dp.scan_images(inv["matched_df"], cache_path=data_work / "image_facts.csv")
    res = dp.clean_regions(inv["regions_df"], facts, cfg)
    mr = res["manual_review"]
    if make_overlays and len(mr):
        mr = dp.make_review_overlays(mr, inv["regions_df"], facts, reports / "review_overlays", rel_to=reports.parent)
    _csv(mr, data_work / "manual_review.csv")
    _csv(res["correction_log"], data_work / "correction_log.csv")
    _csv(res["boxes_clean"], data_work / "boxes_clean.csv")
    out = {"facts": facts, **res, "manual_review": mr}
    unreadable = facts[~facts["open_ok"].astype(bool)]
    out["unreadable"] = unreadable[["image", "origin", "error"]]
    out["facts_summary"] = {
        "images_scanned": int(len(facts)), "unreadable": int(len(unreadable)),
        "distinct_sizes": int(facts[["width", "height"]].drop_duplicates().shape[0]),
        "exif_orientation_not_1": int((facts["exif_orientation"].fillna(1) != 1).sum()),
    }
    return out


def step_duplicates(facts: pd.DataFrame, cfg: dict, data_work, reports=None) -> dict:
    """SHA-256 + pHash groups، بعدين مراجعة أزواج borderline (6..10): metrics آلية + overrides بصرية
    (`<project_root>/borderline_overrides.csv`) + contact sheets. الأزواج اللي verdict=duplicate بتتدمج في نفس الـ group."""
    data_work = ensure_dir(data_work)
    d = cfg["duplicates"]
    res0 = dd.build_duplicate_groups(facts, auto_max=d["phash_hamming_auto"], review_max=d["phash_hamming_review_max"])
    _csv(res0["borderline_df"], data_work / "borderline_pairs.csv")
    overrides = Path(cfg["paths"]["project_root"]) / "borderline_overrides.csv"
    review = br.review_borderline(res0["borderline_df"], facts, overrides, data_work / "borderline_review.csv")
    sheets = []
    if reports is not None and len(review):
        sheets = br.contact_sheets(review, facts, Path(reports) / "borderline_sheets")
    merge = [(a, b) for a, b, v in zip(review.image_a, review.image_b, review.verdict) if v == "duplicate"]
    res = dd.build_duplicate_groups(facts, auto_max=d["phash_hamming_auto"], review_max=d["phash_hamming_review_max"],
                                    extra_pairs=merge)
    res["borderline_review"] = review
    res["stats_before_review"] = res0["stats"]
    res["borderline_sheets"] = sheets
    _csv(res["groups_df"], data_work / "duplicate_groups.csv")
    _csv(res["group_summary"], data_work / "duplicate_group_summary.csv")
    return res


def step_pool_and_split(inv: dict, clean: dict, dup: dict, cfg: dict, data_work, archive_root=None) -> dict:
    """Pool decisions + group-aware iterative stratified split + manifest + proportions report."""
    data_work = ensure_dir(data_work)
    pool = dp.decide_pool(inv["records_df"], clean["facts"], clean["boxes_clean"], clean["exclusion_log"],
                          clean["manual_review"], cfg, inv["images_no_record"], inv["records_no_image"])
    decisions, pool_df = pool["decisions_df"], pool["pool_df"]
    _csv(decisions, data_work / "pool_decisions.csv")
    excl_full = pd.concat([clean["exclusion_log"], dp.image_level_exclusions(decisions)], ignore_index=True)[LOG_COLS]
    excl_full["reason_code"] = excl_full["reason"].map(dp.reason_code)
    qdir = cfg["paths"].get("quarantine_dir") or (Path(data_work) / "quarantine")
    qman = dp.quarantine_images(decisions, clean["facts"], inv["images_no_record"], qdir, archive_dir=archive_root)
    _csv(qman, Path(data_work) / "quarantine_manifest.csv")
    excl_full["quarantine_path"] = excl_full["image"].map(dict(zip(qman["image"], qman["quarantine_path"]))).fillna("")
    _csv(excl_full, data_work / "exclusion_log.csv")
    names = class_names(cfg)
    boxes = clean["boxes_clean"][clean["boxes_clean"]["image"].isin(set(pool_df["image"]))].reset_index(drop=True)
    vec = sp.group_vectors(pool_df, boxes, dup["groups_df"], len(names))
    gsplit = sp.iterative_stratified_group_split(vec, cfg["split"]["ratios"], seed=cfg["seed"])
    manifest = sp.build_manifest(pool_df, dup["groups_df"], gsplit, boxes)
    _csv(manifest, data_work / "split_manifest.csv")
    _csv(boxes, data_work / "boxes_clean.csv")            # بعد فلترة الـ pool: بالظبط اللي هيتكتب كـ labels
    rep = sp.split_report(manifest, boxes, names, cfg["split"]["ratios"])
    prop = rep["instances"].merge(rep["instances_pct"], on="class_name", suffixes=("", "_%"))
    _csv(prop, data_work / "split_class_proportions.csv")
    leak = sp.check_no_group_leak(manifest)
    return {"decisions_df": decisions, "pool_df": pool_df, "quarantine_manifest": qman, "exclusion_log_full": excl_full, "manifest": manifest,
            "boxes_pool": boxes, "split_report": rep, "group_leaks": leak, "group_vectors": vec}


def step_export(manifest, facts, boxes_pool, cfg: dict, archive_root=None) -> dict:
    p = cfg["paths"]
    return ex.export_dataset(manifest, facts, boxes_pool, p["dataset_dir"], class_names(cfg), archive_dir=archive_root)


def step_validate(cfg: dict, data_work) -> pd.DataFrame:
    p = cfg["paths"]
    return ve.validate_export(p["dataset_dir"], class_names(cfg), groups_csv=Path(data_work) / "duplicate_groups.csv",
                              manifest_csv=Path(data_work) / "split_manifest.csv", boxes_csv=Path(data_work) / "boxes_clean.csv",
                              report_csv=Path(data_work) / "final_validation_report.csv")


def step_zip(cfg: dict) -> dict:
    p = cfg["paths"]
    return ex.zip_dataset(p["dataset_dir"], p["dataset_zip"])


def run_all(cfg: dict, root, data_work=None, reports=None, export: bool = True) -> dict:
    """كل الخطوات ورا بعض (بدون عرض). export=False => full scan من غير نسخ صور."""
    data_work = data_work or cfg["paths"]["data_work"]
    reports = reports or cfg["paths"]["reports"]
    inv = step_inventory(root, cfg, data_work)
    clean = step_scan_and_clean(inv, cfg, data_work, reports)
    dup = step_duplicates(clean["facts"], cfg, data_work, reports)
    sp_res = step_pool_and_split(inv, clean, dup, cfg, data_work, archive_root=root)
    out = {"inv": inv, "clean": clean, "dup": dup, "split": sp_res}
    if export:
        out["export"] = step_export(sp_res["manifest"], clean["facts"], sp_res["boxes_pool"], cfg, root)
        out["validation"] = step_validate(cfg, data_work)
        out["zip"] = step_zip(cfg)
    return out
