"""export_dataset.py — Hady: copy images + write YOLO labels + data.yaml + zip (tasks 5, 6, 8).

الـ export بالـ COPY (مش move) — الداتا الأصلية ما بتتلمسش.
Contract (frozen):
    <dataset_dir>/images/{train,val,test}/<name>.jpg
    <dataset_dir>/labels/{train,val,test}/<name>.txt      # 'class_id xc yc w h' (6 decimals) ؛ background = ملف فاضي
    <dataset_dir>/data.yaml                               # path: <dataset_dir> ؛ train/val/test: images/<split> ؛ names: {0..6}
"""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from data_prep import labels_from_boxes
from split import SPLITS


def write_data_yaml(dataset_dir: str | os.PathLike, class_names: dict[int, str]) -> Path:
    """بيكتب data.yaml بـ path مطلق = dataset_dir الحالي (بنستدعيه تاني في أول أي notebook بعد الـ unzip).

    ليه absolute؟ Ultralytics بيحل path النسبي نسبةً لـ datasets_dir بتاعه مش لمكان الـ yaml => ممكن يكسر.
    """
    dataset_dir = Path(dataset_dir)
    d = {"path": dataset_dir.resolve().as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
         "nc": len(class_names), "names": {int(i): n for i, n in sorted(class_names.items())}}
    p = dataset_dir / "data.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def export_dataset(manifest: pd.DataFrame, facts_df: pd.DataFrame, boxes_clean: pd.DataFrame, dataset_dir: str | os.PathLike,
                   class_names: dict[int, str], archive_dir: str | os.PathLike | None = None, progress: bool = True) -> dict:
    """يكوّن dataset_dir من الـ manifest. لو فيه export قديم (images/ labels/ data.yaml) بيتمسح الأول (ده output بتاعنا مش الأصل)."""
    dataset_dir = Path(dataset_dir).resolve()
    if archive_dir is not None:
        a = Path(archive_dir).resolve()
        if dataset_dir == a or a in dataset_dir.parents or dataset_dir in a.parents:
            raise ValueError("dataset_dir لازم يكون بره الـ archive الأصلي (وميكونش أب ليه)!")
    for sub in ("images", "labels"):
        if (dataset_dir / sub).exists():
            shutil.rmtree(dataset_dir / sub)
    (dataset_dir / "data.yaml").unlink(missing_ok=True)
    for sp in SPLITS:
        (dataset_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    src = facts_df.set_index("image")["path"].to_dict()
    labels = labels_from_boxes(boxes_clean)
    rows = manifest[["image", "split"]].itertuples(index=False)
    if progress:
        try:
            from tqdm.auto import tqdm
            rows = tqdm(list(rows), desc="export (copy)")
        except ImportError:
            pass
    n = 0
    for img, sp in rows:
        shutil.copyfile(src[img], dataset_dir / "images" / sp / img)
        txt = "\n".join(labels.get(img, []))
        (dataset_dir / "labels" / sp / (Path(img).stem + ".txt")).write_text(txt + ("\n" if txt else ""), encoding="utf-8")
        n += 1
    yaml_path = write_data_yaml(dataset_dir, class_names)
    return {"dataset_dir": dataset_dir, "n_images": n, "data_yaml": yaml_path}


def zip_dataset(dataset_dir: str | os.PathLike, zip_path: str | os.PathLike) -> dict:
    """يضغط محتوى dataset_dir (images/ labels/ data.yaml في root الـ zip) => dataset.zip.
    الصور JPEG مش بتتضغط فبنخزّنها STORED (أسرع)، والباقي DEFLATED."""
    dataset_dir, zip_path = Path(dataset_dir), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w") as zf:
        for p in sorted(dataset_dir.rglob("*")):
            if p.is_file():
                comp = zipfile.ZIP_STORED if p.suffix.lower() in (".jpg", ".jpeg", ".png") else zipfile.ZIP_DEFLATED
                zf.write(p, p.relative_to(dataset_dir).as_posix(), compress_type=comp)
                n += 1
    os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
    return {"zip_path": zip_path, "files": n, "size_mb": round(zip_path.stat().st_size / 1e6, 2), "testzip_first_bad": bad}
