"""evaluation.py — Part B (Essa): model evaluation.

  find_weights(cfg)                      -> (path, is_stock)  أي weights نقيّم
  evaluate_split(model, ...)             -> per-class P/R/mAP50/mAP50-95 DataFrame (+ ultralytics confusion matrix)
  evaluate_test_once(...)                -> نفس الحاجة على test بس مرة واحدة لكل weights (guard: test_eval_done.json)
  match_predictions(...)                 -> IoU matching بتاعنا: preds_df + gt_df (TP / FP / FN + نوع الخطأ)
  confusion_from_matching / top_confusions / plot_confusion
  miss_rate_table / link_errors_to_stats -> ربط الأخطاء بإحصائيات Part A (حجم الـ box + class)
  save_error_examples                    -> صور FP/FN في reports/charts/errors/

ملاحظة منهجية: error analysis (matching + أمثلة الصور) بنعملها على **val** (بنستخدمها لقرارات التحسين).
test بيتقاس مرة واحدة في الآخر بس (metrics + ultralytics confusion matrix من نفس الـ model.val call).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as an

# ---------------- thresholds for matching / error analysis ----------------
IOU_MATCH = 0.5          # IoU >= 0.5 يعتبر match (نفس تعريف mAP@50)
IOU_LOC_MIN = 0.1        # 0.1 <= IoU < 0.5 => localization error (لقى الجسم بس الـ box مش مظبوط)
CONF_ANALYSIS = 0.25     # conf threshold للـ error analysis (نفس default الـ predict). metrics الرسمية بتتحسب بـ conf=0.001


class TestAlreadyEvaluated(RuntimeError):
    """test set اتقاس قبل كده لنفس الـ weights."""


# =====================================================================================
# weights / model helpers
# =====================================================================================
def find_weights(cfg: dict):
    """models/best.pt (Omar) -> أحدث runs/**/weights/best.pt -> (local فقط) أي *.pt في models (stock). بيرجّع (Path, is_stock)."""
    P = cfg["paths"]
    best = Path(P["models"]) / "best.pt"
    if best.exists():
        return best, False
    runs = sorted(Path(P["runs"]).glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime) if Path(P["runs"]).exists() else []
    if runs:
        return runs[-1], False
    if cfg["mode"] == "local":
        stock = sorted(Path(P["models"]).glob("*.pt"))
        if stock:
            return stock[0], True
    raise FileNotFoundError(f"مفيش weights: مفيش {best} ولا runs/**/weights/best.pt. شغّل 03_Omar_Training الأول.")


def train_imgsz(weights_path, default: int = 640) -> int:
    """imgsz اللي الموديل اتدرّب بيه (من runs/<run>/args.yaml)؛ لو مش موجود -> default. لازم التقييم يستخدم نفس الـ imgsz."""
    import yaml
    a = Path(weights_path).parent.parent / "args.yaml"
    if a.exists():
        v = (yaml.safe_load(a.read_text(encoding="utf-8")) or {}).get("imgsz")
        if isinstance(v, int):
            return v
    return default


def weights_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_matches_task(model, cfg: dict) -> bool:
    names = {int(k): v for k, v in model.names.items()}
    return names == an_names(cfg)


def an_names(cfg):
    return {i: v["final"] for i, v in cfg["class_names"].items()}


# =====================================================================================
# ultralytics metrics (val / test)
# =====================================================================================
def _metrics_to_table(metrics, class_names: dict[int, str], n_inst: dict[int, int] | None = None) -> pd.DataFrame:
    box = metrics.box
    rows = {int(c): box.class_result(i) for i, c in enumerate(box.ap_class_index)}
    out = []
    for cid, name in class_names.items():
        if cid in rows:
            p, r, ap50, ap = rows[cid]
            out.append({"class_id": cid, "class_name": name, "instances": (n_inst or {}).get(cid, np.nan),
                        "precision": float(p), "recall": float(r), "map50": float(ap50), "map50_95": float(ap)})
        else:  # class مش موجود في الـ split
            out.append({"class_id": cid, "class_name": name, "instances": (n_inst or {}).get(cid, 0),
                        "precision": np.nan, "recall": np.nan, "map50": np.nan, "map50_95": np.nan})
    out.append({"class_id": -1, "class_name": "ALL (ultralytics mean)", "instances": sum((n_inst or {}).values()) or np.nan,
                "precision": float(box.mp), "recall": float(box.mr), "map50": float(box.map50), "map50_95": float(box.map)})
    return pd.DataFrame(out)


def _confusion_table(metrics, class_names: dict[int, str]):
    cm = getattr(metrics, "confusion_matrix", None)
    if cm is None:
        return None
    m = np.asarray(cm.matrix)
    labels = list(class_names.values()) + ["background"]
    k = len(labels)
    if m.shape[0] < k:
        return None
    m = m[:k, :k]  # لو الموديل عنده classes أكتر (stock COCO) بنقتصر على الـ 7 + background
    # ultralytics orientation: matrix[pred, true]
    return pd.DataFrame(m, index=[f"pred:{l}" for l in labels], columns=[f"true:{l}" for l in labels])


def label_counts(dataset_dir, split) -> dict[int, int]:
    cnt: dict[int, int] = {}
    for lp in (Path(dataset_dir) / "labels" / split).glob("*.txt"):
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = int(line.split()[0])
                cnt[c] = cnt.get(c, 0) + 1
    return cnt


def evaluate_split(model, data_yaml, split: str, class_names: dict[int, str], imgsz: int = 640, batch: int = 16,
                   device=None, workers: int = 0, project=None, name=None, conf: float = 0.001, iou: float = 0.6):
    """بيشغّل model.val على split ويرجّع (per_class_df, confusion_df). conf=0.001 هو المعتاد لحساب mAP."""
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou, plots=False,
              verbose=False, workers=workers, exist_ok=True)
    if device is not None:
        kw["device"] = device
    if project:
        kw["project"] = str(project)
    if name:
        kw["name"] = name
    metrics = model.val(**kw)
    import yaml
    ds = Path(yaml.safe_load(open(data_yaml, encoding="utf-8"))["path"])
    return _metrics_to_table(metrics, class_names, label_counts(ds, split)), _confusion_table(metrics, class_names)


def evaluate_test_once(cfg: dict, weights_path, data_yaml, model, class_names, imgsz=640, batch=16, device=None,
                       workers=0, allow_rerun: bool = False, rerun_reason: str = "", project=None):
    """test set بيتقاس مرة واحدة بس لكل weights (مفتاحها SHA-256 للملف). التسجيل في reports/test_eval_done.json.

    لو اتقاس قبل كده: بيرمي TestAlreadyEvaluated (ومعاه النتيجة المسجلة) إلا لو allow_rerun=True *و* rerun_reason مكتوب —
    وقتها بيتسجّل override في الـ json (عشان أي حد يشوف إن الـ test اتلمس أكتر من مرة).
    """
    guard = Path(cfg["paths"]["reports"]) / "test_eval_done.json"
    db = json.loads(guard.read_text(encoding="utf-8")) if guard.exists() else {}
    key = weights_sha256(weights_path)
    if key in db and not allow_rerun:
        prev = db[key]
        raise TestAlreadyEvaluated(
            f"test اتقاس قبل كده لنفس الـ weights ({prev['weights_path']}) في {prev['evaluated_at']}: map50={prev['metrics'].get('map50')}, "
            f"map50_95={prev['metrics'].get('map50_95')}. تكرار الـ test = overfitting على الـ test. لو لازم: allow_rerun=True مع rerun_reason.")
    if key in db and allow_rerun and not rerun_reason.strip():
        raise ValueError("allow_rerun=True لازم يتكتب معاه rerun_reason (سبب مبرر).")
    table, cm = evaluate_split(model, data_yaml, "test", class_names, imgsz, batch, device, workers, project, "eval_test")
    allrow = table[table.class_id == -1].iloc[0]
    rec = {"weights_path": str(weights_path), "evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "imgsz": imgsz, "metrics": {"precision": allrow.precision, "recall": allrow.recall, "map50": allrow.map50,
                                       "map50_95": allrow.map50_95}}
    if key in db:  # override
        rec["overrides"] = db[key].get("overrides", []) + [{"at": rec["evaluated_at"], "reason": rerun_reason,
                                                             "previous_metrics": db[key]["metrics"]}]
        rec["first_evaluated_at"] = db[key].get("first_evaluated_at", db[key]["evaluated_at"])
    db[key] = rec
    guard.parent.mkdir(parents=True, exist_ok=True)
    guard.write_text(json.dumps(db, indent=2, default=float), encoding="utf-8")
    return table, cm


def recorded_test_metrics(cfg: dict, weights_path) -> dict | None:
    guard = Path(cfg["paths"]["reports"]) / "test_eval_done.json"
    if not guard.exists():
        return None
    return json.loads(guard.read_text(encoding="utf-8")).get(weights_sha256(weights_path))


# =====================================================================================
# own IoU matching (TP / FP / FN with error types)
# =====================================================================================
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,4) xyxy, b: (m,4) xyxy -> (n,m)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match_image(gt_cls, gt_xyxy, pr_cls, pr_conf, pr_xyxy, iou_thr=IOU_MATCH, loc_min=IOU_LOC_MIN):
    """بيرجّع (pred_info list, gt_info list) لصورة واحدة.

    pass 1: greedy بترتيب الـ conf، بنفس الـ class و IoU>=thr         => TP
    pass 2: الـ preds/GTs اللي فاضلة، IoU>=thr بأي class              => wrong_class (confusion بين class و class)
    الباقي: FN (localization لو فيه pred بنفس الـ class بـ IoU في [loc_min, thr) ، غير كده missed)
            FP (duplicate لو IoU>=thr مع GT بنفس class اتاخد، localization لو IoU في [loc_min,thr) ، غير كده background)
    """
    n_g, n_p = len(gt_cls), len(pr_cls)
    iou = iou_matrix(pr_xyxy, gt_xyxy)  # (preds, gts)
    order = np.argsort(-np.asarray(pr_conf)) if n_p else np.array([], dtype=int)
    p_state = [dict(outcome=None, type=None, gt=-1, iou=0.0, other_cls=-1) for _ in range(n_p)]
    g_state = [dict(outcome=None, type=None, pred=-1, iou=0.0, other_cls=-1) for _ in range(n_g)]
    # pass 1
    for p in order:
        cand = [(iou[p, g], g) for g in range(n_g) if g_state[g]["outcome"] is None and gt_cls[g] == pr_cls[p] and iou[p, g] >= iou_thr]
        if cand:
            v, g = max(cand)
            p_state[p].update(outcome="TP", gt=g, iou=float(v)); g_state[g].update(outcome="TP", pred=int(p), iou=float(v))
    # pass 2: wrong class
    for p in order:
        if p_state[p]["outcome"] is not None:
            continue
        cand = [(iou[p, g], g) for g in range(n_g) if g_state[g]["outcome"] is None and iou[p, g] >= iou_thr]
        if cand:
            v, g = max(cand)
            p_state[p].update(outcome="FP", type="wrong_class", gt=g, iou=float(v), other_cls=int(gt_cls[g]))
            g_state[g].update(outcome="FN", type="wrong_class", pred=int(p), iou=float(v), other_cls=int(pr_cls[p]))
    # leftovers
    for p in range(n_p):
        if p_state[p]["outcome"] is not None:
            continue
        best_g = int(np.argmax(iou[p])) if n_g else -1
        best = float(iou[p, best_g]) if n_g else 0.0
        same_taken = n_g and any(iou[p, g] >= iou_thr and gt_cls[g] == pr_cls[p] for g in range(n_g))
        t = "duplicate" if same_taken else ("localization" if best >= loc_min else "background")
        p_state[p].update(outcome="FP", type=t, gt=best_g if best >= loc_min else -1, iou=best,
                          other_cls=int(gt_cls[best_g]) if best >= loc_min else -1)
    for g in range(n_g):
        if g_state[g]["outcome"] is not None:
            continue
        col = iou[:, g] if n_p else np.array([])
        same = [(col[p], p) for p in range(n_p) if pr_cls[p] == gt_cls[g] and col[p] >= loc_min]
        best = float(col.max()) if n_p else 0.0
        if same:
            v, p = max(same)
            g_state[g].update(outcome="FN", type="localization", pred=int(p), iou=float(v))
        else:
            g_state[g].update(outcome="FN", type="missed", iou=best)
    return p_state, g_state


def _read_labels(label_path: Path, w: int, h: int):
    cls, xyxy = [], []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) == 5:
                c, xc, yc, bw, bh = int(t[0]), *map(float, t[1:])
                cls.append(c); xyxy.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return np.array(cls, dtype=int), np.array(xyxy, dtype=float).reshape(-1, 4)


def match_predictions(model, dataset_dir, split: str, cfg: dict, conf: float = CONF_ANALYSIS, nms_iou: float = 0.6,
                      imgsz: int = 640, device=None, max_images: int | None = None, batch: int = 16):
    """بيشغّل predict على كل صور الـ split ويطابقها مع الـ GT. بيرجّع (preds_df, gt_df, info)."""
    from PIL import Image
    dataset_dir = Path(dataset_dir)
    names = an_names(cfg)
    imgs = sorted(p for p in (dataset_dir / "images" / split).iterdir() if p.suffix.lower() in an.IMG_EXT)
    if max_images:
        imgs = imgs[:max_images]
    prow, grow, dropped = [], [], 0
    kw = dict(conf=conf, iou=nms_iou, imgsz=imgsz, verbose=False, stream=True, batch=batch)
    if device is not None:
        kw["device"] = device
    for ip, r in zip(imgs, model.predict([str(p) for p in imgs], **kw)):
        h, w = r.orig_shape
        gcls, gxy = _read_labels(dataset_dir / "labels" / split / (ip.stem + ".txt"), w, h)
        b = r.boxes
        pcls = b.cls.cpu().numpy().astype(int) if len(b) else np.array([], dtype=int)
        pconf = b.conf.cpu().numpy() if len(b) else np.array([])
        pxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        keep = pcls < len(names)  # classes برا الـ 7 (stock COCO model) بتتشال ومتحسّبة
        dropped += int((~keep).sum())
        pcls, pconf, pxy = pcls[keep], pconf[keep], pxy[keep]
        ps, gs = match_image(gcls, gxy, pcls, pconf, pxy)
        for i, s in enumerate(ps):
            prow.append(dict(image=ip.name, pred_idx=i, cls=int(pcls[i]), conf=float(pconf[i]), x1=pxy[i, 0], y1=pxy[i, 1],
                             x2=pxy[i, 2], y2=pxy[i, 3], outcome=s["outcome"], fp_type=s["type"], gt_idx=s["gt"], iou=s["iou"],
                             other_cls=s["other_cls"]))
        for i, s in enumerate(gs):
            bw, bh = gxy[i, 2] - gxy[i, 0], gxy[i, 3] - gxy[i, 1]
            grow.append(dict(image=ip.name, gt_idx=i, cls=int(gcls[i]), x1=gxy[i, 0], y1=gxy[i, 1], x2=gxy[i, 2], y2=gxy[i, 3],
                             img_w=w, img_h=h, w_px=bw, h_px=bh, area_px=bw * bh, area_rel=bw * bh / (w * h),
                             outcome=s["outcome"], fn_type=s["type"], pred_idx=s["pred"], iou=s["iou"], other_cls=s["other_cls"]))
    preds, gts = pd.DataFrame(prow), pd.DataFrame(grow)
    for df in (preds, gts):
        df["class_name"] = df["cls"].map(names)
    if len(gts):
        gts["size_bucket"] = an.bucket_px(gts["area_px"], cfg)
        gts["rel_bucket"] = an.bucket_rel(gts["area_rel"], cfg)
    info = {"split": split, "images": len(imgs), "conf": conf, "nms_iou": nms_iou, "iou_match": IOU_MATCH,
            "pred_boxes_outside_task_classes_dropped": dropped}
    return preds, gts, info


def confusion_from_matching(preds, gts, class_names: dict[int, str]) -> pd.DataFrame:
    """rows = TRUE class، cols = PREDICTED class، آخر index = background (missed/false alarm). counts."""
    k = len(class_names)
    m = np.zeros((k + 1, k + 1), dtype=int)
    for _, g in gts.iterrows():
        if g.outcome == "TP":
            m[g.cls, g.cls] += 1
        elif g.fn_type == "wrong_class":
            m[g.cls, int(g.other_cls)] += 1
        else:
            m[g.cls, k] += 1
    for _, p in preds.iterrows():
        if p.outcome == "FP" and p.fp_type != "wrong_class":
            m[k, p.cls] += 1  # background -> predicted (false alarm)
    labels = list(class_names.values()) + ["background"]
    return pd.DataFrame(m, index=[f"true:{l}" for l in labels], columns=[f"pred:{l}" for l in labels])


def top_confusions(cm: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """أكبر الخانات خارج القطر (true -> pred) كـ counts و % من instances الـ true class."""
    rows = []
    k = cm.shape[0]
    for i in range(k):
        for j in range(k):
            if i != j and cm.iat[i, j] > 0:
                tot = cm.iloc[i].sum()
                rows.append({"true": cm.index[i][5:], "predicted_as": cm.columns[j][5:], "count": int(cm.iat[i, j]),
                             "pct_of_true_row": round(100 * cm.iat[i, j] / tot, 2) if tot else np.nan})
    df = pd.DataFrame(rows, columns=["true", "predicted_as", "count", "pct_of_true_row"])
    return df.sort_values("count", ascending=False).head(n).reset_index(drop=True)


def plot_confusion(cm: pd.DataFrame, out, title="Confusion matrix (rows = true, columns = predicted)"):
    plt = an._plt()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", an.SEQ[:6])
    m = cm.values.astype(float)
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    k = len(m)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(k)); ax.set_xticklabels([c[5:] for c in cm.columns], rotation=35, ha="right")
    ax.set_yticks(range(k)); ax.set_yticklabels([i[5:] for i in cm.index])
    for i in range(k):
        for j in range(k):
            if m[i, j] > 0:
                ax.text(j, i, f"{int(m[i, j])}\n{100 * norm[i, j]:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if norm[i, j] > 0.5 else an.INK)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    return an._save(fig, out)


# =====================================================================================
# link to Part A
# =====================================================================================
def miss_rate_table(gts: pd.DataFrame, by: str) -> pd.DataFrame:
    """miss rate = FN / GT. by = 'size_bucket' | 'rel_bucket' | 'class_name'"""
    g = gts.groupby(by).agg(n_gt=("outcome", "size"), missed=("outcome", lambda s: int((s == "FN").sum())))
    g["miss_rate"] = (g.missed / g.n_gt).round(4)
    order = {"size_bucket": an.PX_ORDER, "rel_bucket": an.REL_ORDER}.get(by)
    if order:
        g = g.reindex(order).fillna(0)
    return g.reset_index()


def fn_type_table(gts, preds) -> pd.DataFrame:
    fn = gts[gts.outcome == "FN"].fn_type.value_counts()
    fp = preds[preds.outcome == "FP"].fp_type.value_counts() if len(preds) else pd.Series(dtype=int)
    rows = [{"kind": "FN (missed GT)", "type": k, "count": int(v)} for k, v in fn.items()]
    rows += [{"kind": "FP (extra prediction)", "type": k, "count": int(v)} for k, v in fp.items()]
    return pd.DataFrame(rows, columns=["kind", "type", "count"])


def link_errors_to_stats(gts: pd.DataFrame, dist: pd.DataFrame | None = None, min_n: int = 30) -> str:
    """فقرة markdown بتربط الأخطاء بـ Part A. كل جملة شرطية على الأرقام."""
    L = []
    n = len(gts)
    if n == 0:
        return "No ground-truth boxes in this split."
    miss = int((gts.outcome == "FN").sum())
    L.append(f"- Overall at conf>={CONF_ANALYSIS}, IoU>={IOU_MATCH}: {miss} of {n} GT boxes missed (miss rate {100 * miss / n:.1f}%).")
    if miss == 0:
        return "\n".join(L + ["- No misses, so nothing to link to box size."])
    for by, lab in (("size_bucket", "absolute size"), ("rel_bucket", "relative size")):
        t = miss_rate_table(gts, by)
        t = t[t.n_gt >= min_n]
        if len(t) >= 2:
            worst = t.loc[t.miss_rate.idxmax()]
            share_gt = 100 * worst.n_gt / n
            share_miss = 100 * worst.missed / miss
            L.append(f"- By {lab}: miss rate " + ", ".join(f"{r[by]} {100 * r.miss_rate:.1f}% (n={int(r.n_gt)})" for _, r in t.iterrows()) +
                     f". The `{worst[by]}` bucket holds {share_gt:.1f}% of GT boxes but {share_miss:.1f}% of the misses" +
                     (" → misses are concentrated there (consider higher `imgsz` / more data for those boxes)." if share_miss >= 1.3 * share_gt else
                      " → misses are not concentrated in one size bucket."))
    t = miss_rate_table(gts, "class_name")
    t = t[t.n_gt >= min_n]
    if len(t):
        w = t.loc[t.miss_rate.idxmax()]
        b = t.loc[t.miss_rate.idxmin()]
        s = f"- By class: highest miss rate `{w.class_name}` {100 * w.miss_rate:.1f}% (n={int(w.n_gt)}), lowest `{b.class_name}` {100 * b.miss_rate:.1f}% (n={int(b.n_gt)})."
        if dist is not None and len(dist):
            row = dist[dist.class_name == w.class_name]
            if len(row):
                share = float(row.pct_instances.iloc[0])
                uni = 100 / len(dist)
                s += (f" In Part A this class is {share:.1f}% of instances (uniform share {uni:.1f}%)" +
                      (" → consistent with the class being under-represented." if share < 0.5 * uni else " → it is NOT rare, so the misses are not just a data-quantity issue (look at size / confusion with other classes)."))
        L.append(s)
    wc = gts[(gts.outcome == "FN") & (gts.fn_type == "wrong_class")]
    L.append(f"- Of the {miss} misses, {len(wc)} ({100 * len(wc) / miss:.1f}%) were found but labelled as another class (confusion), the rest are missed or badly localised.")
    return "\n".join(L)


# =====================================================================================
# charts / error examples
# =====================================================================================
def chart_miss_rates(gts, out_dir) -> list[str]:
    plt = an._plt()
    outs = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, by, order, ttl in ((axes[0], "size_bucket", an.PX_ORDER, "Miss rate by absolute size"),
                               (axes[1], "rel_bucket", an.REL_ORDER, "Miss rate by relative size")):
        t = miss_rate_table(gts, by)
        ax.bar(t[by], 100 * t.miss_rate, color=an.CAT[0], width=0.6)
        for i, (r_, n_) in enumerate(zip(t.miss_rate, t.n_gt)):
            ax.text(i, 100 * r_, f"{100 * r_:.0f}%\nn={int(n_)}", ha="center", va="bottom", fontsize=8, color=an.INK2)
        ax.set_ylim(0, max(10, 100 * t.miss_rate.max() * 1.3)); ax.grid(axis="x", visible=False)
        ax.set_ylabel("% of GT boxes missed"); ax.set_title(ttl)
    outs.append(an._save(fig, Path(out_dir) / "miss_rate_by_size.png"))
    t = miss_rate_table(gts, "class_name").sort_values("miss_rate")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(t.class_name, 100 * t.miss_rate, color=an.CAT[0], height=0.6)
    for y, (r_, n_) in enumerate(zip(t.miss_rate, t.n_gt)):
        ax.text(100 * r_, y, f" {100 * r_:.0f}% (n={int(n_)})", va="center", fontsize=8, color=an.INK2)
    ax.set_xlim(0, max(10, 100 * t.miss_rate.max() * 1.3)); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of GT boxes missed"); ax.set_title("Miss rate by class")
    outs.append(an._save(fig, Path(out_dir) / "miss_rate_by_class.png"))
    return outs


def _font(size):
    from PIL import ImageFont
    for f in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def draw_image(img_path, gts_img: pd.DataFrame, preds_img: pd.DataFrame, names, out_path, max_side=1100):
    """GT أخضر (TP) / أحمر-وردي (FN)، predictions: أزرق (TP) / برتقالي (FP)."""
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert("RGB")
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    d = ImageDraw.Draw(im)
    f = _font(max(12, int(im.width / 60)))
    lw = max(2, int(im.width / 400))
    for _, g in gts_img.iterrows():
        col = _hex("#008300") if g.outcome == "TP" else _hex("#d55181")
        d.rectangle([g.x1 * s, g.y1 * s, g.x2 * s, g.y2 * s], outline=col, width=lw)
        tag = f"GT {names[g.cls]}" + ("" if g.outcome == "TP" else f" [FN:{g.fn_type}]")
        d.text((g.x1 * s + 3, g.y1 * s + 2), tag, fill=col, font=f)
    for _, p in preds_img.iterrows():
        col = _hex("#2a78d6") if p.outcome == "TP" else _hex("#eb6834")
        d.rectangle([p.x1 * s, p.y1 * s, p.x2 * s, p.y2 * s], outline=col, width=lw)
        tag = f"{names[p.cls]} {p.conf:.2f}" + ("" if p.outcome == "TP" else f" [FP:{p.fp_type}]")
        d.text((p.x1 * s + 3, max(0, p.y2 * s - f.size - 3)), tag, fill=col, font=f)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=88)
    return str(out_path)


def save_error_examples(preds, gts, dataset_dir, split, cfg, out_dir, per_type: int = 4, seed: int = 42) -> pd.DataFrame:
    """FN (missed / wrong_class / localization) و FP (background / wrong_class / duplicate / localization): per_type صور لكل نوع."""
    names = an_names(cfg)
    img_dir = Path(dataset_dir) / "images" / split
    rng = np.random.default_rng(seed)
    rows, used = [], set()
    out_dir = Path(out_dir)
    jobs = [("FN", t, gts[(gts.outcome == "FN") & (gts.fn_type == t)], "area_px") for t in ("missed", "wrong_class", "localization")]
    if len(preds):
        jobs += [("FP", t, preds[(preds.outcome == "FP") & (preds.fp_type == t)], "conf") for t in ("background", "wrong_class", "duplicate", "localization")]
    for kind, t, df, key in jobs:
        if df.empty:
            continue
        # FN: عشوائي ثابت (seed) عشان العينة مش متحيزة للكبير/الصغير؛ FP: أعلى conf (أخطر false alarms)
        cand = df.sort_values(key, ascending=False) if kind == "FP" else df.iloc[rng.permutation(len(df))]
        k = 0
        for _, r in cand.iterrows():
            if (kind, r.image) in used:
                continue
            used.add((kind, r.image))
            fn = f"{kind}_{t}_{k + 1:02d}_{Path(r.image).stem}.jpg"
            draw_image(img_dir / r.image, gts[gts.image == r.image], preds[preds.image == r.image] if len(preds) else preds,
                       names, out_dir / fn)
            rows.append({"file": fn, "kind": kind, "type": t, "image": r.image,
                         "class": names.get(int(r.cls)), "detail": f"area_px={r.area_px:.0f}" if kind == "FN" else f"conf={r.conf:.2f}"})
            k += 1
            if k >= per_type:
                break
    return pd.DataFrame(rows, columns=["file", "kind", "type", "image", "class", "detail"])
