"""analysis.py — Part A (Essa): dataset analysis. كل الأرقام بتتحسب من الداتا نفسها (labels + أبعاد الصور).

مصدرين للداتا (نفس الـ schema بالظبط):
  * load_boxes_from_dataset(dataset_dir)  : من الـ YOLO export (labels + أبعاد الصور من الـ header)  <- المصدر الرسمي (Colab)
  * load_boxes_from_csv(data_work)        : من boxes_clean.csv + split_manifest.csv                  <- للـ full local scan

boxes DataFrame columns:
  image, split, class_id, class_name, img_w, img_h, xc, yc, w_rel, h_rel, area_rel, w_px, h_px, area_px, aspect
images DataFrame columns:
  image, split, img_w, img_h, n_boxes     (صور الـ background ليها n_boxes=0)

CLI (full local scan):
  python -X utf8 src/analysis.py --source csv --data-work _local/full_scan/data_work --out _local/full_scan/reports \
         --label "full local annotation scan"
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# palette (dataviz skill reference palette, light mode, categorical slots in fixed order)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SPLIT_COL = {"train": CAT[0], "val": CAT[1], "test": CAT[2]}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue ramp light->dark

PX_ORDER = ["small", "medium", "large"]
REL_ORDER = ["tiny", "small", "medium", "large"]

# ---- thresholds used only to *phrase* insights (every number printed comes from data) ----
RARE_FRACTION_OF_UNIFORM = 0.5   # class is "rare" if its share < 0.5 * (1/n_classes)
IMBALANCE_MILD, IMBALANCE_SEVERE = 3.0, 10.0
SMALL_SHARE_FLAG = 0.20          # >=20% of boxes small (at train resolution) => suggest bigger imgsz
CROWDED_N = 5                    # image with >= 5 boxes = "crowded"
SPLIT_DRIFT_PP = 2.0             # percentage points
LOW_EVAL_INSTANCES = 50          # class with < 50 instances in val/test => noisy metrics


# =====================================================================================
# loading
# =====================================================================================
def _add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    df["w_px"] = df["w_rel"] * df["img_w"]
    df["h_px"] = df["h_rel"] * df["img_h"]
    df["area_rel"] = df["w_rel"] * df["h_rel"]
    df["area_px"] = df["w_px"] * df["h_px"]
    df["aspect"] = df["w_px"] / df["h_px"].replace(0, np.nan)
    return df


def load_boxes_from_dataset(dataset_dir, class_names: dict[int, str], splits=SPLITS):
    """يقرا labels/*.txt + أبعاد الصور الحقيقية (PIL header فقط، سريع) من الـ exported dataset."""
    from PIL import Image
    dataset_dir = Path(dataset_dir)
    box_rows, img_rows = [], []
    for sp in splits:
        img_dir, lab_dir = dataset_dir / "images" / sp, dataset_dir / "labels" / sp
        if not img_dir.exists():
            continue
        for ip in sorted(img_dir.iterdir()):
            if ip.suffix.lower() not in IMG_EXT:
                continue
            with Image.open(ip) as im:
                w, h = im.size
            lp = lab_dir / (ip.stem + ".txt")
            n = 0
            if lp.exists():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
                    box_rows.append((ip.name, sp, c, w, h, xc, yc, bw, bh))
                    n += 1
            img_rows.append((ip.name, sp, w, h, n))
    boxes = pd.DataFrame(box_rows, columns=["image", "split", "class_id", "img_w", "img_h", "xc", "yc", "w_rel", "h_rel"])
    boxes["class_name"] = boxes["class_id"].map(class_names)
    boxes = _add_geometry(boxes)
    images = pd.DataFrame(img_rows, columns=["image", "split", "img_w", "img_h", "n_boxes"])
    return _finalize(boxes), images


def load_boxes_from_csv(data_work, class_names: dict[int, str]):
    """boxes_clean.csv ∩ split_manifest.csv (الصور اللي في الـ pool بس). أبعاد الصور من boxes_clean / image_facts.csv."""
    dw = Path(data_work)
    b = pd.read_csv(dw / "boxes_clean.csv")
    m = pd.read_csv(dw / "split_manifest.csv")[["image", "split"]]
    b = b.merge(m, on="image", how="inner")
    boxes = pd.DataFrame({
        "image": b["image"], "split": b["split"], "class_id": b["class_id"].astype(int),
        "img_w": b["img_w"], "img_h": b["img_h"], "xc": b["x_center"], "yc": b["y_center"],
        "w_rel": b["width"], "h_rel": b["height"]})
    boxes["class_name"] = boxes["class_id"].map(class_names)
    boxes = _add_geometry(boxes)
    sizes = b.drop_duplicates("image").set_index("image")[["img_w", "img_h"]]
    cnt = b.groupby("image").size().rename("n_boxes")
    images = m.copy()
    images = images.join(sizes, on="image").join(cnt, on="image")
    facts = dw / "image_facts.csv"
    if facts.exists() and images["img_w"].isna().any():  # background images (لا boxes) محتاجة أبعاد
        f = pd.read_csv(facts)[["image", "width", "height"]].drop_duplicates("image").set_index("image")
        for a, bcol in (("img_w", "width"), ("img_h", "height")):
            images[a] = images[a].fillna(images["image"].map(f[bcol]))
    images["n_boxes"] = images["n_boxes"].fillna(0).astype(int)
    return _finalize(boxes), images


def _finalize(boxes: pd.DataFrame) -> pd.DataFrame:
    boxes = boxes.reset_index(drop=True)
    return boxes


def ensure_dataset(cfg: dict) -> Path:
    """يتأكد إن الـ exported dataset موجود في dataset_dir. على Colab: لو مش موجود بيفك dataset.zip (من Drive) في /content/dataset
    ويعيد توليد data.yaml (path مطلق) بـ export_dataset.write_data_yaml. بيرجّع مسار data.yaml."""
    import zipfile
    from common import class_names as _cn
    from export_dataset import write_data_yaml
    P = cfg["paths"]
    ds = Path(P["dataset_dir"])
    has = (ds / "images" / "train").exists() and any((ds / "images" / "train").iterdir())
    if not has:
        z = Path(P["dataset_zip"]) if P.get("dataset_zip") else None
        if z is None or not z.exists():
            raise FileNotFoundError(f"مفيش dataset في {ds} ولا zip في {z}. شغّل 01_Hady الأول.")
        ds.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ds)
        print("unzipped", z, "->", ds)
    return write_data_yaml(ds, _cn(cfg))


# =====================================================================================
# size buckets
# =====================================================================================
def bucket_px(area_px, cfg: dict):
    """COCO-style (مساحة مطلقة على أبعاد الصورة الأصلية): small < 32², medium 32²..96², large > 96²."""
    s, m = cfg["size_buckets_px"]["small_max"], cfg["size_buckets_px"]["medium_max"]
    return pd.cut(area_px, [-np.inf, s, m, np.inf], labels=PX_ORDER, right=False).astype(str)


def bucket_rel(area_rel, cfg: dict):
    r = cfg.get("size_buckets_rel", {"tiny_max": 0.01, "small_max": 0.05, "medium_max": 0.20})
    return pd.cut(area_rel, [-np.inf, r["tiny_max"], r["small_max"], r["medium_max"], np.inf], labels=REL_ORDER,
                  right=False).astype(str)


def add_buckets(boxes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    boxes = boxes.copy()
    boxes["size_bucket"] = bucket_px(boxes["area_px"], cfg)
    boxes["rel_bucket"] = bucket_rel(boxes["area_rel"], cfg)
    return boxes


def effective_area_px(boxes: pd.DataFrame, imgsz: int) -> pd.Series:
    """المساحة بعد ما YOLO يصغّر الصورة (letterbox: long side = imgsz). بتبيّن الـ box صغير قد إيه *وقت التدريب*."""
    scale = imgsz / boxes[["img_w", "img_h"]].max(axis=1)
    return boxes["area_px"] * scale ** 2


# =====================================================================================
# tables
# =====================================================================================
def dataset_overview(boxes, images, class_names) -> pd.DataFrame:
    sizes = images.groupby(["img_w", "img_h"]).size().sort_values(ascending=False)
    top = sizes.index[0] if len(sizes) else (None, None)
    rows = [
        ("images", len(images)), ("images with >=1 box", int((images.n_boxes > 0).sum())),
        ("background images (0 boxes)", int((images.n_boxes == 0).sum())),
        ("boxes (instances)", len(boxes)), ("classes in data", boxes.class_id.nunique()),
        ("classes expected", len(class_names)),
        ("distinct image sizes", len(sizes)),
        ("most common image size", f"{int(top[0])}x{int(top[1])} ({int(sizes.iloc[0])} images)" if len(sizes) else "-"),
        ("image width min/median/max", f"{images.img_w.min():.0f} / {images.img_w.median():.0f} / {images.img_w.max():.0f}"),
        ("image height min/median/max", f"{images.img_h.min():.0f} / {images.img_h.median():.0f} / {images.img_h.max():.0f}"),
    ]
    for sp in SPLITS:
        rows.append((f"images [{sp}]", int((images.split == sp).sum())))
        rows.append((f"boxes [{sp}]", int((boxes.split == sp).sum())))
    return pd.DataFrame(rows, columns=["metric", "value"])


def class_distribution(boxes, class_names) -> pd.DataFrame:
    n_img = boxes.image.nunique()
    g = boxes.groupby("class_id").agg(instances=("image", "size"), images_with_class=("image", "nunique"))
    g = g.reindex(list(class_names)).fillna(0).astype(int)
    g.insert(0, "class_name", [class_names[i] for i in g.index])
    g["pct_instances"] = (100 * g.instances / max(g.instances.sum(), 1)).round(2)
    g["pct_images_with_class"] = (100 * g.images_with_class / max(n_img, 1)).round(2)
    return g.reset_index()


def imbalance_ratio(dist: pd.DataFrame) -> dict:
    nz = dist[dist.instances > 0]
    if nz.empty:
        return {"ratio": float("nan")}
    mx, mn = nz.loc[nz.instances.idxmax()], nz.loc[nz.instances.idxmin()]
    return {"ratio": float(mx.instances / mn.instances), "max_class": mx.class_name, "max_n": int(mx.instances),
            "min_class": mn.class_name, "min_n": int(mn.instances),
            "classes_with_zero": dist[dist.instances == 0].class_name.tolist()}


def objects_per_image(images: pd.DataFrame) -> dict:
    n = images.n_boxes
    return {"mean": round(float(n.mean()), 3), "median": float(n.median()), "min": int(n.min()), "max": int(n.max()),
            "std": round(float(n.std()), 3), "p95": float(n.quantile(0.95)),
            f"share_ge_{CROWDED_N}": round(float((n >= CROWDED_N).mean()), 4),
            "share_background": round(float((n == 0).mean()), 4)}


def objects_per_image_hist(images) -> pd.DataFrame:
    vc = images.n_boxes.value_counts().sort_index()
    return pd.DataFrame({"n_boxes": vc.index, "images": vc.values, "pct": (100 * vc.values / len(images)).round(2)})


def box_size_stats(boxes) -> pd.DataFrame:
    cols = ["w_px", "h_px", "area_px", "w_rel", "h_rel", "area_rel", "aspect"]
    d = boxes[cols].describe(percentiles=[.05, .25, .5, .75, .95]).T
    return d.round(4).reset_index().rename(columns={"index": "feature"})


def bucket_table(boxes, col="size_bucket", order=PX_ORDER) -> pd.DataFrame:
    vc = boxes[col].value_counts().reindex(order).fillna(0).astype(int)
    return pd.DataFrame({col: vc.index, "instances": vc.values, "pct": (100 * vc.values / max(len(boxes), 1)).round(2)})


def size_by_class(boxes, class_names) -> dict[str, pd.DataFrame]:
    """counts + % لكل class × bucket، وإحصائيات المساحة لكل class."""
    out = {}
    for col, order, key in (("size_bucket", PX_ORDER, "px"), ("rel_bucket", REL_ORDER, "rel")):
        ct = pd.crosstab(boxes.class_id, boxes[col]).reindex(index=list(class_names), columns=order).fillna(0).astype(int)
        pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).round(2)
        ct.insert(0, "class_name", [class_names[i] for i in ct.index])
        pct.insert(0, "class_name", [class_names[i] for i in pct.index])
        out[f"{key}_counts"], out[f"{key}_pct"] = ct.reset_index(), pct.reset_index()
    g = boxes.groupby("class_id")[["area_px", "w_px", "h_px", "area_rel"]].median().reindex(list(class_names)).round(4)
    g.insert(0, "class_name", [class_names[i] for i in g.index])
    g = g.rename(columns={c: f"median_{c}" for c in ["area_px", "w_px", "h_px", "area_rel"]})
    out["median_size"] = g.reset_index()
    return out


def split_comparison(boxes, images, class_names, cfg) -> dict[str, pd.DataFrame]:
    rows = []
    for sp in SPLITS:
        b, im = boxes[boxes.split == sp], images[images.split == sp]
        if im.empty:
            continue
        rows.append({"split": sp, "images": len(im), "boxes": len(b), "boxes_per_image_mean": round(im.n_boxes.mean(), 3),
                     "boxes_per_image_median": float(im.n_boxes.median()), "background_images": int((im.n_boxes == 0).sum()),
                     "median_area_px": round(b.area_px.median(), 1), "median_area_rel": round(b.area_rel.median(), 5),
                     "pct_small_px": round(100 * (b.size_bucket == "small").mean(), 2),
                     "pct_medium_px": round(100 * (b.size_bucket == "medium").mean(), 2),
                     "pct_large_px": round(100 * (b.size_bucket == "large").mean(), 2)})
    summary = pd.DataFrame(rows)
    cls = pd.crosstab(boxes.class_id, boxes.split).reindex(index=list(class_names), columns=[s for s in SPLITS if s in set(boxes.split)]).fillna(0).astype(int)
    cls_pct = (100 * cls / cls.sum()).round(2)
    for d in (cls, cls_pct):
        d.insert(0, "class_name", [class_names[i] for i in d.index])
    sz = pd.crosstab(boxes.split, boxes.size_bucket).reindex(columns=PX_ORDER).fillna(0)
    sz_pct = (100 * sz.div(sz.sum(axis=1), axis=0)).round(2)
    # total-variation distance of class distribution vs train (0 = identical, 1 = disjoint)
    tvd = {}
    if "train" in cls_pct:
        for sp in cls_pct.columns[1:]:
            if sp != "train":
                tvd[sp] = round(0.5 * float((cls_pct["train"] / 100 - cls_pct[sp] / 100).abs().sum()), 4)
    maxdev = {sp: round(float((cls_pct["train"] - cls_pct[sp]).abs().max()), 2) for sp in tvd}
    return {"summary": summary, "class_counts": cls.reset_index(), "class_pct": cls_pct.reset_index(),
            "size_pct": sz_pct.reset_index(), "drift": pd.DataFrame({"split": list(tvd), "class_tvd_vs_train": list(tvd.values()),
                                                                     "max_class_pct_diff_pp": [maxdev[s] for s in tvd]})}


def effective_small_table(boxes, cfg, imgszs=(640, 1024)) -> pd.DataFrame:
    s = cfg["size_buckets_px"]["small_max"]
    rows = [{"imgsz": "original", "pct_small": round(100 * (boxes.area_px < s).mean(), 2),
             "median_area_px": round(boxes.area_px.median(), 1)}]
    for z in imgszs:
        a = effective_area_px(boxes, z)
        rows.append({"imgsz": z, "pct_small": round(100 * (a < s).mean(), 2), "median_area_px": round(a.median(), 1)})
    return pd.DataFrame(rows)


# =====================================================================================
# charts (matplotlib; dataviz skill: thin marks, recessive grid, direct labels, fixed categorical order)
# =====================================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    return plt


def _save(fig, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def _cls_colors(class_names, ids):
    return [CAT[i % len(CAT)] for i in ids]


def chart_class_distribution(dist, ratio, out, subtitle=""):
    plt = _plt()
    d = dist.sort_values("instances")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(d.class_name, d.instances, color=_cls_colors(None, d.class_id), height=0.62)
    ax.grid(axis="y", visible=False)
    for y, (n, p) in enumerate(zip(d.instances, d.pct_instances)):
        ax.text(n + d.instances.max() * 0.01, y, f"{n:,}  ({p:.1f}%)", va="center", color=INK2, fontsize=9)
    ax.set_xlim(0, d.instances.max() * 1.22)
    ax.set_xlabel("instances (boxes)")
    r = ratio.get("ratio")
    ax.set_title(f"Class distribution — imbalance ratio {r:.1f}x (max/min)" if r == r else "Class distribution")
    if subtitle:
        ax.text(0, -0.2, "source: " + subtitle, transform=ax.transAxes, fontsize=8, color=MUTED)
    return _save(fig, out)


def chart_objects_per_image(hist, stats, out):
    plt = _plt()
    h = hist.copy()
    cap = 12
    if len(h) > cap + 1:
        tail = h[h.n_boxes > cap]
        h = pd.concat([h[h.n_boxes <= cap], pd.DataFrame({"n_boxes": [cap + 1], "images": [tail.images.sum()], "pct": [tail.pct.sum()]})])
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [str(int(v)) if v <= cap else f">{cap}" for v in h.n_boxes]
    ax.bar(labels, h.images, color=CAT[0], width=0.7)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("boxes per image")
    ax.set_ylabel("images")
    ax.set_title(f"Objects per image — mean {stats['mean']}, median {stats['median']:g}, max {stats['max']}")
    return _save(fig, out)


def chart_box_distributions(boxes, out_dir):
    plt = _plt()
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, lab in zip(axes, ["w_px", "h_px"], ["box width (px, original image)", "box height (px, original image)"]):
        x = boxes[col].clip(lower=1)
        ax.hist(x, bins=np.logspace(np.log10(x.min()), np.log10(x.max()), 50), color=CAT[0])
        ax.set_xscale("log"); ax.set_xlabel(lab); ax.set_ylabel("boxes")
        med = x.median()
        ax.axvline(med, color=CAT[1], lw=1.5)
        ax.text(med, ax.get_ylim()[1] * 0.95, f" median {med:.0f}px", color=INK2, fontsize=9, va="top")
    axes[0].set_title("Box width / height (log x)")
    out.append(_save(fig, Path(out_dir) / "box_width_height.png"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    a = boxes.area_px.clip(lower=1)
    axes[0].hist(a, bins=np.logspace(np.log10(a.min()), np.log10(a.max()), 50), color=CAT[0])
    axes[0].set_xscale("log"); axes[0].set_xlabel("box area (px², original image)"); axes[0].set_ylabel("boxes")
    axes[0].set_title("Box area (absolute)")
    for v, lab in ((1024, "32²"), (9216, "96²")):
        axes[0].axvline(v, color=CAT[1], lw=1.2, ls="--")
        axes[0].text(v, axes[0].get_ylim()[1] * 0.95, " " + lab, color=INK2, fontsize=9, va="top")
    r = (boxes.area_rel * 100).clip(lower=1e-3)
    axes[1].hist(r, bins=np.logspace(np.log10(r.min()), np.log10(r.max()), 50), color=CAT[2])
    axes[1].set_xscale("log"); axes[1].set_xlabel("box area (% of image)"); axes[1].set_ylabel("boxes")
    axes[1].set_title("Box area (relative)")
    out.append(_save(fig, Path(out_dir) / "box_area.png"))
    return out


def chart_buckets(tab_px, tab_rel, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, t, col, ttl in ((axes[0], tab_px, "size_bucket", "Absolute size (COCO, original px)"),
                            (axes[1], tab_rel, "rel_bucket", "Relative size (% of image area)")):
        ax.bar(t[col], t.instances, color=CAT[0], width=0.6)
        ax.grid(axis="x", visible=False)
        for i, (n, p) in enumerate(zip(t.instances, t.pct)):
            ax.text(i, n, f"{p:.1f}%", ha="center", va="bottom", color=INK2, fontsize=9)
        ax.set_ylim(0, t.instances.max() * 1.15)
        ax.set_title(ttl); ax.set_ylabel("boxes")
    return _save(fig, out)


def chart_size_by_class(pct_df, order, title, out, class_ids=None):
    plt = _plt()
    shades = {"px": ["#cde2fb", "#3987e5", "#0d366b"], "rel": ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"]}
    cols = shades["px"] if len(order) == 3 else shades["rel"]
    d = pct_df.set_index("class_name")[order]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    left = np.zeros(len(d))
    for c, col in zip(order, cols):
        v = d[c].fillna(0).values
        ax.barh(d.index, v, left=left, color=col, label=c, height=0.62, edgecolor=SURFACE, linewidth=1.5)
        for y, (l, w) in enumerate(zip(left, v)):
            if w >= 7:
                ax.text(l + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8,
                        color="#0b0b0b" if col in ("#cde2fb", "#9ec5f4", "#6da7ec") else "#ffffff")
        left += v
    ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of the class's boxes"); ax.set_title(title)
    ax.legend(ncol=len(order), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return _save(fig, out)


def chart_size_boxplot(boxes, class_names, out):
    plt = _plt()
    ids = list(class_names)
    data = [np.log10(boxes.loc[boxes.class_id == i, "area_px"].clip(lower=1)) for i in ids]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.55,
                    medianprops=dict(color=INK, lw=1.5))
    for p, i in zip(bp["boxes"], ids):
        p.set_facecolor(CAT[i % len(CAT)]); p.set_edgecolor(SURFACE)
    ax.set_yticklabels([class_names[i] for i in ids])
    ticks = [2, 3, 4, 5, 6, 7]
    ax.set_xticks(ticks); ax.set_xticklabels([f"10^{t}" for t in ticks])
    for v, lab in ((math.log10(1024), "32²"), (math.log10(9216), "96²")):
        ax.axvline(v, color=MUTED, ls="--", lw=1); ax.text(v, 0.55, " " + lab, color=INK2, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("box area (px², original image, log)"); ax.set_title("Box size by class (median, IQR)")
    return _save(fig, out)


def chart_split_comparison(sc, class_names, out_dir):
    plt = _plt()
    out = []
    pct = sc["class_pct"].set_index("class_name")
    sp_cols = [c for c in pct.columns if c in SPLITS]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(pct)); w = 0.26
    for k, s in enumerate(sp_cols):
        ax.bar(x + (k - 1) * w, pct[s], w - 0.03, color=SPLIT_COL[s], label=s)
    ax.set_xticks(x); ax.set_xticklabels(pct.index, rotation=20, ha="right")
    ax.grid(axis="x", visible=False); ax.set_ylabel("% of the split's boxes")
    ax.set_title("Class distribution per split")
    ax.legend(ncol=3, frameon=False, loc="upper right")
    out.append(_save(fig, Path(out_dir) / "split_class_distribution.png"))
    sz = sc["size_pct"].set_index("split")[PX_ORDER]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(PX_ORDER))
    for k, s in enumerate([s for s in SPLITS if s in sz.index]):
        ax.bar(x + (k - 1) * w, sz.loc[s], w - 0.03, color=SPLIT_COL[s], label=s)
    ax.set_xticks(x); ax.set_xticklabels(PX_ORDER); ax.grid(axis="x", visible=False)
    ax.set_ylabel("% of the split's boxes"); ax.set_title("Size buckets per split")
    ax.legend(ncol=3, frameon=False, loc="upper right")
    out.append(_save(fig, Path(out_dir) / "split_size_buckets.png"))
    return out


# =====================================================================================
# insights (every sentence is conditional on computed numbers)
# =====================================================================================
def generate_insights(boxes, images, class_names, cfg, source_label: str, imgszs=(640, 1024)) -> str:
    L = [f"# Insights for training (for Omar)", "",
         f"> Source of the numbers: **{source_label}** — {len(images):,} images, {len(boxes):,} boxes. "
         "Every number below is computed from the data; the wording changes with the numbers.", ""]
    dist = class_distribution(boxes, class_names)
    imb = imbalance_ratio(dist)
    n_cls = len(class_names)

    # 1) imbalance
    L.append("## 1. Class imbalance")
    r = imb["ratio"]
    L.append(f"- Largest class `{imb['max_class']}` = {imb['max_n']:,} boxes, smallest `{imb['min_class']}` = {imb['min_n']:,} → imbalance ratio **{r:.1f}x**.")
    if imb["classes_with_zero"]:
        L.append(f"- WARNING: classes with zero instances: {imb['classes_with_zero']}.")
    rare = dist[dist.pct_instances < 100 * RARE_FRACTION_OF_UNIFORM / n_cls]
    dom = dist[dist.pct_instances > 100 * 2.0 / n_cls]
    if len(rare):
        L.append("- Under-represented classes (< half of a uniform share of {:.1f}%): ".format(100 / n_cls) +
                 ", ".join(f"`{a}` ({p:.1f}%)" for a, p in zip(rare.class_name, rare.pct_instances)) + ".")
    else:
        L.append(f"- No class is below half of a uniform share ({100 / n_cls:.1f}%).")
    if len(dom):
        L.append("- Dominant classes (> 2x a uniform share): " + ", ".join(f"`{a}` ({p:.1f}%)" for a, p in zip(dom.class_name, dom.pct_instances)) + ".")
    if r < IMBALANCE_MILD:
        L.append(f"- Ratio < {IMBALANCE_MILD:g}: mild imbalance. Baseline training without special handling is reasonable; compare per-class AP afterwards.")
    elif r < IMBALANCE_SEVERE:
        L.append(f"- Ratio between {IMBALANCE_MILD:g} and {IMBALANCE_SEVERE:g}: moderate imbalance. Run the baseline first, then check per-class recall/AP of the rare classes; "
                 "if they lag, try one imbalance experiment (e.g. class-aware sampling / image-level oversampling of images containing rare classes) — one change at a time.")
    else:
        L.append(f"- Ratio >= {IMBALANCE_SEVERE:g}: severe imbalance. Plan an imbalance experiment from the start (oversample images with rare classes, tune `cls` loss gain) and report per-class AP, not only overall mAP.")
    # rare-class eval support
    sp_counts = pd.crosstab(boxes.class_name, boxes.split)
    low = [(c, sp, int(sp_counts.loc[c, sp])) for c in sp_counts.index for sp in ("val", "test") if sp in sp_counts and sp_counts.loc[c, sp] < LOW_EVAL_INSTANCES]
    if low:
        L.append("- Classes with fewer than {} instances in an evaluation split (per-class metrics will be noisy): ".format(LOW_EVAL_INSTANCES) +
                 ", ".join(f"`{c}` in {sp} ({n})" for c, sp, n in low) + ".")
    else:
        L.append(f"- Every class has >= {LOW_EVAL_INSTANCES} instances in both val and test, so per-class metrics rest on a reasonable number of boxes (min val = {int(sp_counts['val'].min()) if 'val' in sp_counts else 'n/a'}, min test = {int(sp_counts['test'].min()) if 'test' in sp_counts else 'n/a'}).")

    # 2) size
    L += ["", "## 2. Object size and `imgsz`"]
    px = bucket_table(boxes, "size_bucket", PX_ORDER)
    L.append("- Absolute size on the ORIGINAL image (COCO-style): " + ", ".join(f"{a} {p:.1f}%" for a, p in zip(px.size_bucket, px.pct)) + ".")
    eff = effective_small_table(boxes, cfg, imgszs)
    for _, e in eff.iterrows():
        if e.imgsz != "original":
            L.append(f"- After letterbox resize to `imgsz={e.imgsz}` (long side), {e.pct_small:.1f}% of boxes are < 32² px (median area {e.median_area_px:.0f} px²).")
    e640 = eff[eff.imgsz == imgszs[0]].pct_small.iloc[0]
    e_hi = eff[eff.imgsz == imgszs[-1]].pct_small.iloc[0]
    if e640 >= 100 * SMALL_SHARE_FLAG:
        L.append(f"- {e640:.1f}% small boxes at imgsz={imgszs[0]} (>= {100 * SMALL_SHARE_FLAG:.0f}%): small objects are likely to hurt recall → "
                 f"a `imgsz={imgszs[-1]}` experiment is justified (it lowers the small share to {e_hi:.1f}%), at higher GPU memory/time cost (smaller batch, fewer epochs on free Colab).")
    else:
        L.append(f"- Only {e640:.1f}% small boxes at imgsz={imgszs[0]} (< {100 * SMALL_SHARE_FLAG:.0f}%): `imgsz={imgszs[0]}` is probably enough; try {imgszs[-1]} only if "
                 "the evaluation shows misses concentrated on small boxes (02B reports miss rate per size bucket).")
    rel = bucket_table(boxes, "rel_bucket", REL_ORDER)
    L.append("- Relative size (share of image area): " + ", ".join(f"{a} {p:.1f}%" for a, p in zip(rel.rel_bucket, rel.pct)) + ".")
    big = float((boxes.area_rel > 0.5).mean() * 100)
    L.append(f"- {big:.1f}% of boxes cover more than half of the image" + (" — large boxes are common, so aggressive crop/scale augmentation could cut boxes; keep `scale` moderate." if big >= 10 else "."))
    # size by class
    sbc = size_by_class(boxes, class_names)
    pc = sbc["px_pct"].set_index("class_name")
    sm = pc["small"].dropna()
    if len(sm):
        hi, lo = sm.idxmax(), sm.idxmin()
        L.append(f"- Size differs by class: highest share of small boxes = `{hi}` ({sm[hi]:.1f}%), lowest = `{lo}` ({sm[lo]:.1f}%)."
                 + (" The spread is large, so rare+small classes need attention (check their recall)." if sm.max() - sm.min() >= 20 else " The spread is modest."))
    ms = sbc["median_size"].set_index("class_name")["median_area_px"]
    L.append(f"- Median box area ranges from {ms.min():.0f} px² (`{ms.idxmin()}`) to {ms.max():.0f} px² (`{ms.idxmax()}`), ratio {ms.max() / max(ms.min(), 1):.1f}x.")
    # image size heterogeneity
    nsz = images.groupby(["img_w", "img_h"]).ngroups
    lo_res = float((images[["img_w", "img_h"]].max(axis=1) < imgszs[0]).mean() * 100)
    hi_res = float((images[["img_w", "img_h"]].max(axis=1) > 2 * imgszs[0]).mean() * 100)
    L.append(f"- Images come in {nsz} different sizes; {hi_res:.1f}% have a long side > {2 * imgszs[0]} px (strong down-scaling at imgsz={imgszs[0]}), {lo_res:.1f}% are smaller than {imgszs[0]} px (up-scaled).")

    # 3) crowding
    L += ["", "## 3. Crowded images"]
    o = objects_per_image(images)
    L.append(f"- Boxes per image: mean {o['mean']}, median {o['median']:g}, min {o['min']}, max {o['max']}, 95th percentile {o['p95']:g}.")
    L.append(f"- {100 * o[f'share_ge_{CROWDED_N}']:.1f}% of images have >= {CROWDED_N} boxes; {100 * o['share_background']:.1f}% are background (no boxes).")
    if o["max"] > 100:
        L.append("- Max boxes in one image exceeds 100: check `max_det` (default 300 is fine) and look at that image for annotation problems.")
    if o[f"share_ge_{CROWDED_N}"] >= 0.15:
        L.append("- A noticeable share of crowded images: overlapping boxes → NMS `iou` threshold matters at inference; mosaic augmentation is useful (more objects per sample).")
    else:
        L.append("- Few crowded images: NMS/`max_det` defaults should be fine; scenes are mostly sparse.")
    if o["share_background"] == 0:
        L.append("- No background images: the model never sees damage-free images in training, so false positives on clean cars are not penalised by data — worth testing in the app (Saudi's no-damage tests).")

    # 4) boxes shape
    asp = boxes.aspect.dropna()
    ext = float(((asp > 4) | (asp < 0.25)).mean() * 100)
    L += ["", "## 4. Box shape", f"- Aspect ratio w/h: median {asp.median():.2f}, 5th–95th percentile {asp.quantile(.05):.2f}–{asp.quantile(.95):.2f}; {ext:.1f}% of boxes are very elongated (> 4:1 or < 1:4)."]
    if ext >= 10:
        L.append("- Many elongated boxes (typical of scratches): avoid heavy rotation/shear augmentation, which distorts them.")

    # 5) splits
    L += ["", "## 5. Split quality"]
    sc = split_comparison(add_buckets(boxes, cfg) if "size_bucket" not in boxes else boxes, images, class_names, cfg)
    for _, r_ in sc["drift"].iterrows():
        L.append(f"- `{r_.split}` vs train: class-distribution total-variation distance {r_.class_tvd_vs_train:.4f}, largest per-class gap {r_.max_class_pct_diff_pp:.2f} percentage points.")
    if len(sc["drift"]) and (sc["drift"].max_class_pct_diff_pp > SPLIT_DRIFT_PP).any():
        L.append(f"- At least one split differs from train by more than {SPLIT_DRIFT_PP:g} pp in some class: the stratification is weaker than expected — tell Hady.")
    else:
        L.append(f"- All gaps <= {SPLIT_DRIFT_PP:g} pp: splits are representative of train; val/test metrics can be compared with train distribution without reweighting.")
    s = sc["summary"].set_index("split")
    if "pct_small_px" in s:
        spread = s.pct_small_px.max() - s.pct_small_px.min()
        L.append(f"- Share of small boxes per split: " + ", ".join(f"{k} {v:.1f}%" for k, v in s.pct_small_px.items()) +
                 (" — differs noticeably between splits." if spread >= 3 else " — consistent."))

    L += ["", "## 6. Checklist for the training notebook (derived from the points above)",
          f"- [ ] Baseline `imgsz={imgszs[0]}`; " + (f"plan an `imgsz={imgszs[-1]}` experiment (small share {e640:.1f}%)." if e640 >= 100 * SMALL_SHARE_FLAG else f"`imgsz={imgszs[-1]}` only if evaluation shows small-object misses."),
          "- [ ] " + ("Plan an imbalance experiment (ratio {:.1f}x).".format(r) if r >= IMBALANCE_MILD else "Imbalance is mild (ratio {:.1f}x): no special handling needed up front.".format(r)),
          "- [ ] Log per-class AP for: " + (", ".join(f"`{a}`" for a in rare.class_name) if len(rare) else "all classes (none is rare by the definition above)") + ".",
          "- [ ] Select the best model on val only; test is evaluated once at the end (02B)."]
    return "\n".join(L) + "\n"


# =====================================================================================
# run everything (used by CLI; the notebook calls the same functions cell by cell)
# =====================================================================================
def save_csv(df, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return str(path)


def run_all(boxes, images, class_names, cfg, out_dir, source_label, insights_path=None) -> dict:
    out_dir = Path(out_dir)
    csv, ch = out_dir / "csv", out_dir / "charts"
    boxes = add_buckets(boxes, cfg)
    res = {"boxes": boxes}
    res["overview"] = dataset_overview(boxes, images, class_names); save_csv(res["overview"], csv / "dataset_overview.csv")
    dist = class_distribution(boxes, class_names); imb = imbalance_ratio(dist)
    res["class_dist"], res["imbalance"] = dist, imb
    save_csv(dist, csv / "class_distribution.csv")
    chart_class_distribution(dist, imb, ch / "class_distribution.png", source_label)
    ops = objects_per_image(images); hist = objects_per_image_hist(images)
    res["objects_per_image"] = ops
    save_csv(pd.DataFrame([ops]), csv / "objects_per_image_stats.csv"); save_csv(hist, csv / "objects_per_image_hist.csv")
    chart_objects_per_image(hist, ops, ch / "objects_per_image.png")
    res["box_stats"] = box_size_stats(boxes); save_csv(res["box_stats"], csv / "box_size_stats.csv")
    chart_box_distributions(boxes, ch)
    tpx, trel = bucket_table(boxes, "size_bucket", PX_ORDER), bucket_table(boxes, "rel_bucket", REL_ORDER)
    save_csv(tpx, csv / "size_buckets_px.csv"); save_csv(trel, csv / "size_buckets_rel.csv")
    chart_buckets(tpx, trel, ch / "size_buckets.png"); res["buckets"] = (tpx, trel)
    eff = effective_small_table(boxes, cfg); save_csv(eff, csv / "small_share_by_imgsz.csv"); res["effective_small"] = eff
    sbc = size_by_class(boxes, class_names)
    for k, v in sbc.items():
        save_csv(v, csv / f"size_by_class_{k}.csv")
    chart_size_by_class(sbc["px_pct"], PX_ORDER, "Absolute size buckets by class", ch / "size_by_class_px.png")
    chart_size_by_class(sbc["rel_pct"], REL_ORDER, "Relative size buckets by class", ch / "size_by_class_rel.png")
    chart_size_boxplot(boxes, class_names, ch / "size_by_class_boxplot.png"); res["size_by_class"] = sbc
    sc = split_comparison(boxes, images, class_names, cfg)
    for k, v in sc.items():
        save_csv(v, csv / f"split_comparison_{k}.csv")
    chart_split_comparison(sc, class_names, ch); res["split"] = sc
    txt = generate_insights(boxes, images, class_names, cfg, source_label)
    res["insights"] = txt
    if insights_path:
        Path(insights_path).parent.mkdir(parents=True, exist_ok=True)
        Path(insights_path).write_text(txt, encoding="utf-8")
    return res


def main():
    from common import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["dataset", "csv"], default="dataset")
    ap.add_argument("--data-work", default=None)
    ap.add_argument("--out", default=None, help="output reports dir (contains csv/ charts/)")
    ap.add_argument("--insights", default=None)
    ap.add_argument("--label", default="exported dataset")
    a = ap.parse_args()
    cfg = load_config()
    names = {i: v["final"] for i, v in cfg["class_names"].items()}
    P = cfg["paths"]
    if a.source == "csv":
        boxes, images = load_boxes_from_csv(a.data_work or P["data_work"], names)
    else:
        boxes, images = load_boxes_from_dataset(P["dataset_dir"], names)
    out = a.out or P["reports"]
    res = run_all(boxes, images, names, cfg, out, a.label, a.insights or Path(out) / "insights_for_training.md")
    print(res["class_dist"].to_string(index=False)); print(res["imbalance"])


if __name__ == "__main__":
    main()
