"""borderline_review.py — Hady: مراجعة أزواج الـ pHash borderline (Hamming 6..10) بشكل آلي + overrides بصرية + contact sheets.

لكل زوج بنحسب metrics مستقلة عن pHash 64-bit:
  - ssim      : SSIM على grayscale 256x256 (Gaussian window 11, sigma 1.5)
  - phash256  : Hamming بين pHash بـ hash_size=16 (256 bit) مقسوم على 256  (hash بمقياس تاني)
  - orb_inl   : عدد ORB matches اللي عدّت RANSAC (homography) ، orb_ratio = inliers / min(kp_a, kp_b)
  - same_aspect: نفس الـ aspect ratio (±2%)
الـ verdict الآلي:
  duplicate      : ssim >= SSIM_DUP  أو  (orb_ratio >= ORB_DUP و orb_inl >= 40)
  not_duplicate  : ssim <  SSIM_NOT  و orb_ratio < ORB_NOT
  uncertain      : غير كده  (بتتراجع بصريًا)
بعد كده `borderline_overrides.csv` (قرارات بصرية يدوية: image_a,image_b,verdict,note) بتتطبّق فوق الآلي.
الناتج borderline_review.csv: image_a,image_b,hamming,ssim,phash256_norm,orb_inliers,orb_ratio,same_aspect,auto_verdict,verdict,method,note
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SSIM_DUP, SSIM_NOT = 0.80, 0.45
ORB_DUP, ORB_NOT = 0.35, 0.15


def _gray(path: str, size: int = 256) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = g(a), g(b)
    saa, sbb, sab = g(a * a) - mu_a ** 2, g(b * b) - mu_b ** 2, g(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(m.mean())


def orb_inliers(path_a: str, path_b: str) -> tuple[int, float]:
    def load(p):
        with Image.open(p) as im:
            g = np.asarray(im.convert("L"))
        s = 640 / max(g.shape)
        return cv2.resize(g, None, fx=s, fy=s) if s < 1 else g
    ga, gb = load(path_a), load(path_b)
    orb = cv2.ORB_create(1000)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, 0.0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return 0, 0.0
    src = np.float32([ka[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inl = int(mask.sum()) if mask is not None else 0
    return inl, inl / max(1, min(len(ka), len(kb)))


def _phash256(path: str) -> int:
    import imagehash
    with Image.open(path) as im:
        return int(str(imagehash.phash(im, hash_size=16)), 16)


def review_borderline(borderline_df: pd.DataFrame, facts_df: pd.DataFrame, overrides_csv: str | os.PathLike | None = None,
                      out_csv: str | os.PathLike | None = None) -> pd.DataFrame:
    path = facts_df.set_index("image")["path"].to_dict()
    size = facts_df.set_index("image")[["width", "height"]].to_dict("index")
    rows = []
    for r in borderline_df.itertuples(index=False):
        pa, pb = path[r.image_a], path[r.image_b]
        s = ssim(_gray(pa), _gray(pb))
        h = bin(_phash256(pa) ^ _phash256(pb)).count("1") / 256
        inl, ratio = orb_inliers(pa, pb)
        ra = size[r.image_a]["width"] / size[r.image_a]["height"]
        rb = size[r.image_b]["width"] / size[r.image_b]["height"]
        same_aspect = abs(ra - rb) / max(ra, rb) < 0.02
        if (s >= SSIM_DUP or (ratio >= ORB_DUP and inl >= 40)) and same_aspect:
            auto = "duplicate"
        elif s < SSIM_NOT and ratio < ORB_NOT:
            auto = "not_duplicate"
        else:
            auto = "uncertain"
        rows.append({"image_a": r.image_a, "image_b": r.image_b, "hamming": int(r.hamming), "ssim": round(s, 3),
                     "phash256_norm": round(h, 3), "orb_inliers": inl, "orb_ratio": round(ratio, 3),
                     "same_aspect": bool(same_aspect), "auto_verdict": auto, "verdict": auto,
                     "method": "auto:ssim+orb+phash256", "note": ""})
    df = pd.DataFrame(rows, columns=["image_a", "image_b", "hamming", "ssim", "phash256_norm", "orb_inliers", "orb_ratio",
                                     "same_aspect", "auto_verdict", "verdict", "method", "note"])
    if overrides_csv and Path(overrides_csv).is_file() and len(df):
        ov = pd.read_csv(overrides_csv).fillna("")
        key = {(a, b): (v, n) for a, b, v, n in zip(ov.image_a, ov.image_b, ov.verdict, ov.note)}
        key.update({(b, a): vn for (a, b), vn in list(key.items())})
        for i, r in df.iterrows():
            if (r.image_a, r.image_b) in key:
                v, n = key[(r.image_a, r.image_b)]
                df.at[i, "verdict"], df.at[i, "note"], df.at[i, "method"] = v, n, "manual_visual (override)"
    df["verdict"] = df["verdict"].replace({"uncertain": "uncertain_not_merged"})
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding="utf-8")
    return df


def contact_sheets(review_df: pd.DataFrame, facts_df: pd.DataFrame, out_dir: str | os.PathLike, per_sheet: int = 10,
                   thumb: int = 280) -> list[Path]:
    """montage: كل زوج = [A | B] + caption بالـ metrics. 2 أزواج في الصف."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = facts_df.set_index("image")["path"].to_dict()
    outs = []
    pairs = list(review_df.itertuples(index=False))
    for s in range(0, len(pairs), per_sheet):
        chunk = pairs[s:s + per_sheet]
        cell_w, cell_h = thumb * 2 + 10, int(thumb * 0.75) + 34
        rows_n = (len(chunk) + 1) // 2
        sheet = Image.new("RGB", (cell_w * 2 + 10, cell_h * rows_n), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for k, r in enumerate(chunk):
            cx, cy = (k % 2) * (cell_w + 10), (k // 2) * cell_h
            for j, img in enumerate((r.image_a, r.image_b)):
                with Image.open(path[img]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((thumb, int(thumb * 0.75)))
                    sheet.paste(im, (cx + j * (thumb + 10), cy + 34))
            d.text((cx + 2, cy + 2), f"#{s + k}  h={r.hamming} ssim={r.ssim} orb={r.orb_inliers}/{r.orb_ratio} "
                                      f"aspect={'=' if r.same_aspect else '!='} auto={r.auto_verdict}", fill=(255, 255, 0))
            d.text((cx + 2, cy + 16), f"{r.image_a[:26]} | {r.image_b[:26]}", fill=(200, 200, 200))
        fn = out_dir / f"borderline_sheet_{s // per_sheet + 1:02d}.jpg"
        sheet.save(fn, quality=85)
        outs.append(fn)
    return outs
