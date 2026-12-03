"""split.py — Hady: group-aware iterative-stratified 70/15/15 split.

المشكلة: نقسم الـ pool لـ train/val/test بحيث
  (1) كل duplicate group (exact + near) يفضل بالكامل في split واحد  => مفيش data leakage.
  (2) توزيع الـ classes (عدد الـ instances) قريب من 70/15/15 في كل split  => multi-label stratification.
  (3) عدد الصور قريب من 70/15/15.

الحل: iterative stratification (Sechidis et al. 2011) بس على مستوى الـ GROUP مش الصورة:
  - كل group = عنصر واحد بـ vector:  [n_images, count_class0 ... count_class6]  (مجموع كل صور الـ group)
  - الـ desired لكل split = ratio × المجموع الكلي لكل عمود.
  - كل مرة نختار أندر class لسه فيه عناصر موزعتش (أصغر مجموع متبقي > 0)، ونوزّع العناصر اللي فيها الـ class ده
    واحد واحد على الـ split اللي لسه محتاج أكبر كمية من الـ class ده (tie-break: الأكتر احتياجًا لصور، بعدين random بـ seed).
  - عناصر من غير boxes (backgrounds) بتتوزّع في الآخر حسب نقص عدد الصور.
ليه مش المكتبة جاهزة (iterstrat)? لأنها بتتعامل مع كل عنصر كأنه وزن 1 وlabels ثنائية؛ عندنا groups بأوزان مختلفة (1..N صورة)
و counts بدل presence. التعديل الوحيد عن الـ paper: داخل نفس الـ class بنرتّب العناصر من الأكبر للأصغر (عشان الكبار يتوزعوا
وفي مرونة، والصغار يظبطوا التوازن في الآخر).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "test"]


def group_vectors(pool_df: pd.DataFrame, boxes_clean: pd.DataFrame, groups_df: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """index = duplicate_group_id ؛ columns: n_images, c0..c{K-1} (instances)."""
    img_grp = groups_df.set_index("image")["duplicate_group_id"]
    pool = pool_df[["image"]].copy()
    pool["gid"] = pool["image"].map(img_grp)
    if pool["gid"].isna().any():
        raise ValueError(f"صور في الـ pool مالهاش duplicate_group_id: {pool.loc[pool.gid.isna(), 'image'].head().tolist()}")
    b = boxes_clean[boxes_clean["image"].isin(set(pool["image"]))].copy()
    b["gid"] = b["image"].map(img_grp)
    counts = b.pivot_table(index="gid", columns="class_id", values="region_idx", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=range(n_classes), fill_value=0)
    counts.columns = [f"c{i}" for i in range(n_classes)]
    n_img = pool.groupby("gid").size().rename("n_images")
    vec = pd.concat([n_img, counts], axis=1).fillna(0).astype(int)
    vec.index.name = "duplicate_group_id"
    return vec


def iterative_stratified_group_split(vec: pd.DataFrame, ratios: dict, seed: int = 42, refine: bool = True,
                                     refine_passes: int = 4) -> pd.Series:
    """vec: output of group_vectors (col0 = n_images, باقي الأعمدة = classes). Returns Series gid -> split."""
    names = list(ratios)
    r = np.array([ratios[k] for k in names], float)
    r = r / r.sum()
    X = vec.to_numpy(dtype=float)
    G, C = X.shape
    desired = r[:, None] * X.sum(axis=0)[None, :]     # (S, C)
    remaining = desired.copy()
    assign = np.full(G, -1, int)
    rng = np.random.default_rng(seed)
    tie = rng.permutation(G)                           # random tie-break ثابت بالـ seed
    unassigned = np.ones(G, bool)

    def place(i: int, col: int) -> None:
        cand = np.flatnonzero(np.isclose(remaining[:, col], remaining[:, col].max()))
        if len(cand) > 1:                              # tie-break 1: الأكتر احتياجًا للصور
            m = remaining[cand, 0]
            cand = cand[np.isclose(m, m.max())]
        s = cand[0] if len(cand) == 1 else cand[rng.integers(len(cand))]
        assign[i] = s
        remaining[s, :] -= X[i, :]
        unassigned[i] = False

    while unassigned.any():
        mass = (X[unassigned, 1:]).sum(axis=0)        # المتبقي من كل class بين العناصر اللي لسه
        pos = np.flatnonzero(mass > 0)
        if len(pos) == 0:
            break
        col = 1 + pos[np.argmin(mass[pos])]           # أندر class
        idx = np.flatnonzero(unassigned & (X[:, col] > 0))
        order = idx[np.lexsort((tie[idx], -X[idx, col]))]   # الأكبر الأول، tie بالـ seed
        for i in order:
            place(int(i), col)
    rest = np.flatnonzero(unassigned)                  # groups من غير boxes (backgrounds)
    for i in rest[np.lexsort((tie[rest], -X[rest, 0]))]:
        place(int(i), 0)
    if refine:
        assign = _refine(assign, X, desired, rng, passes=refine_passes)
    return pd.Series([names[k] for k in assign], index=vec.index, name="split")


def _refine(assign: np.ndarray, X: np.ndarray, desired: np.ndarray, rng, passes: int = 4) -> np.ndarray:
    """Local search بعد الـ greedy: بيحرّك groups بين الـ splits لو ده بيقلّل
    cost = sum over (split, column) of ((assigned - desired) / column_total)^2   (الأعمدة = images + كل class).
    ليه؟ الـ greedy بيظبط الـ classes بدقة بس ممكن يسيب نسبة عدد الصور بعيدة (لاحظناها 66.8/16.6/16.6 على الداتا الكاملة).
    كل نقلة بتتقبل بس لو الـ cost نزل => الـ group integrity محفوظة (بنحرّك group كامل)."""
    S = desired.shape[0]
    tot = np.maximum(X.sum(axis=0), 1.0)
    cur = np.zeros_like(desired)
    for s in range(S):
        cur[s] = X[assign == s].sum(axis=0)
    for _ in range(passes):
        moved = 0
        for i in rng.permutation(len(assign)):
            a = assign[i]
            base = (((cur[a] - desired[a]) / tot) ** 2).sum()
            best, best_gain = a, 1e-15
            for b in range(S):
                if b == a:
                    continue
                new_a, new_b = cur[a] - X[i], cur[b] + X[i]
                gain = base + (((cur[b] - desired[b]) / tot) ** 2).sum()                     - (((new_a - desired[a]) / tot) ** 2).sum() - (((new_b - desired[b]) / tot) ** 2).sum()
                if gain > best_gain:
                    best, best_gain = b, gain
            if best != a:
                cur[a] -= X[i]
                cur[best] += X[i]
                assign[i] = best
                moved += 1
        if moved == 0:
            break
    return assign


def build_manifest(pool_df: pd.DataFrame, groups_df: pd.DataFrame, group_split: pd.Series,
                   boxes_clean: pd.DataFrame) -> pd.DataFrame:
    """split_manifest: image, split, duplicate_group_id (+ origin, n_boxes)."""
    g = groups_df.set_index("image")["duplicate_group_id"]
    m = pool_df[["image", "origin"]].copy()
    m["duplicate_group_id"] = m["image"].map(g)
    m["split"] = m["duplicate_group_id"].map(group_split)
    nb = boxes_clean.groupby("image").size()
    m["n_boxes"] = m["image"].map(nb).fillna(0).astype(int)
    m = m.sort_values(["split", "image"]).reset_index(drop=True)
    return m[["image", "split", "duplicate_group_id", "origin", "n_boxes"]]


def split_report(manifest: pd.DataFrame, boxes_clean: pd.DataFrame, class_names: dict, ratios: dict) -> dict:
    """Class proportions per split (instances + images-containing-class) + deviation from target ratios."""
    b = boxes_clean.merge(manifest[["image", "split"]], on="image")
    names = [class_names[i] for i in sorted(class_names)]
    inst = b.pivot_table(index="class_name", columns="split", values="region_idx", aggfunc="count", fill_value=0)
    inst = inst.reindex(index=names, columns=SPLITS, fill_value=0)
    inst["total"] = inst.sum(axis=1)
    pct_inst = inst[SPLITS].div(inst["total"], axis=0).mul(100).round(2)
    imgs = b.drop_duplicates(["image", "class_name"]).pivot_table(index="class_name", columns="split", values="image",
                                                                  aggfunc="count", fill_value=0)
    imgs = imgs.reindex(index=names, columns=SPLITS, fill_value=0)
    imgs["total"] = imgs.sum(axis=1)
    pct_imgs = imgs[SPLITS].div(imgs["total"], axis=0).mul(100).round(2)
    sizes = manifest.groupby("split").agg(images=("image", "size"), groups=("duplicate_group_id", "nunique"),
                                          boxes=("n_boxes", "sum")).reindex(SPLITS)
    sizes["images_%"] = (sizes["images"] / sizes["images"].sum() * 100).round(2)
    sizes["boxes_%"] = (sizes["boxes"] / sizes["boxes"].sum() * 100).round(2)
    target = {k: v * 100 / sum(ratios.values()) for k, v in ratios.items()}
    dev = (pct_inst - pd.Series(target)).abs()
    summary = {"max_abs_deviation_instances_pct_points": float(dev.to_numpy().max()),
               "worst_class": str(dev.max(axis=1).idxmax()),
               "target_pct": {k: round(v, 2) for k, v in target.items()}}
    return {"sizes": sizes.reset_index(), "instances": inst.reset_index(), "instances_pct": pct_inst.reset_index(),
            "images_with_class": imgs.reset_index(), "images_with_class_pct": pct_imgs.reset_index(), "summary": summary}


def check_no_group_leak(manifest: pd.DataFrame) -> pd.DataFrame:
    """groups اللي موجودة في أكتر من split (لازم تطلع فاضية)."""
    n = manifest.groupby("duplicate_group_id")["split"].nunique()
    return n[n > 1].rename("n_splits").reset_index()
