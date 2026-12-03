"""dup_detect.py — Hady: duplicate / near-duplicate groups (SHA-256 exact + pHash near) with union-find.

القواعد (spec section 1):
  - exact duplicate  = نفس الـ SHA-256 (نفس الـ bytes)
  - near duplicate   = pHash Hamming distance <= 5  (بيتجمّعوا في نفس الـ group)
  - borderline       = Hamming 6..10  (بتتسجّل في CSV للمراجعة بس، مش بتتجمّع)
  - ممنوع التجميع بالـ filename/timestamp.
Groups بتتبني بـ union-find (connected components) عشان لو A~B و B~C يبقوا A,B,C في group واحد.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    """popcount لـ uint64 array (يشتغل على أي numpy)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.uint8)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return _POP8[b].sum(axis=-1).astype(np.uint8)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]


def pairs_within_hamming(hashes: np.ndarray, max_dist: int, chunk: int = 256):
    """كل الأزواج (i<j) اللي Hamming distance بينهم <= max_dist. بيرجّع (i, j, d) arrays.
    O(N^2) بس vectorized بـ chunks: ~14k صورة => ثواني."""
    n = len(hashes)
    I, J, D = [], [], []
    for s in range(0, n, chunk):
        blk = hashes[s:s + chunk]
        x = np.bitwise_xor(blk[:, None], hashes[None, :])      # (c, n) uint64
        d = _popcount64(x)
        rows, cols = np.nonzero(d <= max_dist)
        keep = cols > (rows + s)                                # i<j فقط
        rows, cols = rows[keep], cols[keep]
        I.append(rows + s)
        J.append(cols)
        D.append(d[rows, cols])
    if not I:
        return np.array([], int), np.array([], int), np.array([], np.uint8)
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def build_duplicate_groups(facts_df: pd.DataFrame, auto_max: int = 5, review_max: int = 10,
                           extra_pairs: list[tuple[str, str]] | None = None) -> dict:
    """facts_df لازم فيه: image, origin, sha256, phash (hex)  — الصور التالفة (open_ok False) بتتتجاهل.

    Returns:
      groups_df     : image, origin, duplicate_group_id, group_size, sha256, phash, reason (singleton|exact|near|exact+near)
      group_summary : group_id, size, n_exact_edges, n_near_edges, origins, images (كل أعضاء الـ group)
      borderline_df : image_a, image_b, hamming, same_group_already (الأزواج 6..10)
      stats         : dict أرقام للـ log
    """
    df = facts_df[facts_df["open_ok"] == True].reset_index(drop=True).copy()  # noqa: E712
    n = len(df)
    uf = UnionFind(n)
    exact_edges = near_edges = 0
    in_exact = np.zeros(n, bool)
    in_near = np.zeros(n, bool)

    # 1) exact: نفس SHA-256
    for _, idx in df.groupby("sha256").indices.items():
        if len(idx) > 1:
            for k in idx[1:]:
                uf.union(int(idx[0]), int(k))
                exact_edges += 1
            in_exact[idx] = True

    # 2) near: pHash hamming <= auto_max (و borderline لحد review_max)
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    I, J, D = pairs_within_hamming(hashes, review_max)
    auto = D <= auto_max
    for i, j in zip(I[auto], J[auto]):
        if df.at[int(i), "sha256"] != df.at[int(j), "sha256"]:
            near_edges += 1
        uf.union(int(i), int(j))
        in_near[[int(i), int(j)]] = True

    # 3) أزواج borderline اتراجعت (آليًا + بصريًا) وطلعت duplicate فعلًا => union إضافي
    in_review = np.zeros(n, bool)
    if extra_pairs:
        pos = {im: k for k, im in enumerate(df["image"])}
        for a, b in extra_pairs:
            if a in pos and b in pos:
                uf.union(pos[a], pos[b])
                in_review[[pos[a], pos[b]]] = True

    roots = np.array([uf.find(i) for i in range(n)])
    df["_root"] = roots
    # ids ثابتة: ترتيب الـ groups بأصغر اسم صورة فيها
    first_name = df.groupby("_root")["image"].min().sort_values()
    gid = {r: f"G{k:05d}" for k, r in enumerate(first_name.index, start=1)}
    df["duplicate_group_id"] = df["_root"].map(gid)
    df["group_size"] = df.groupby("_root")["image"].transform("size")
    reason = np.where(in_exact & in_near, "exact+near", np.where(in_exact, "exact", np.where(in_near, "near", np.where(in_review, "borderline_reviewed", "singleton"))))
    df["reason"] = np.where(df["group_size"] > 1, reason, "singleton")
    # لو الصورة في group بسبب chain بس (مش هي نفسها طرف edge)
    df.loc[(df["group_size"] > 1) & (df["reason"] == "singleton"), "reason"] = "chain"

    groups_df = df[["image", "origin", "duplicate_group_id", "group_size", "sha256", "phash", "reason"]] \
        .sort_values(["duplicate_group_id", "image"]).reset_index(drop=True)

    multi = df[df["group_size"] > 1]
    rows = []
    for g, sub in multi.groupby("duplicate_group_id"):
        rows.append({"duplicate_group_id": g, "size": len(sub), "origins": "+".join(sorted(sub["origin"].unique())),
                     "n_unique_sha256": sub["sha256"].nunique(), "images": ";".join(sorted(sub["image"]))})
    group_summary = pd.DataFrame(rows, columns=["duplicate_group_id", "size", "origins", "n_unique_sha256", "images"])

    bl = ~auto
    gi = df["duplicate_group_id"].to_numpy()
    names = df["image"].to_numpy()
    borderline_df = pd.DataFrame({
        "image_a": names[I[bl]], "image_b": names[J[bl]], "hamming": D[bl].astype(int),
        "group_a": gi[I[bl]], "group_b": gi[J[bl]], "same_group_already": gi[I[bl]] == gi[J[bl]],
    }).sort_values(["hamming", "image_a"]).reset_index(drop=True)

    sizes = df.groupby("_root").size()
    stats = {
        "images_hashed": n, "groups_total": int(len(sizes)), "singleton_groups": int((sizes == 1).sum()),
        "multi_image_groups": int((sizes > 1).sum()), "images_in_multi_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()) if n else 0, "exact_edges": exact_edges, "near_edges_non_exact": near_edges,
        "borderline_pairs_6_10": int(len(borderline_df)),
        "borderline_pairs_merged_after_review": len(extra_pairs or []),
        "borderline_pairs_not_already_grouped": int((~borderline_df["same_group_already"]).sum()),
        "groups_spanning_train_and_val": int((group_summary["origins"] == "train+val").sum()) if len(group_summary) else 0,
        "group_size_histogram": {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
    }
    return {"groups_df": groups_df, "group_summary": group_summary, "borderline_df": borderline_df, "stats": stats}
