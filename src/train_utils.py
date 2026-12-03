"""train_utils.py — Omar (Member 3, Model Training).

كل منطق التدريب هنا؛ الـ notebook (03_Omar_Training.ipynb) رفيع: import + call + show + log_result.

الأقسام:
  1. Dataset + GPU      : prepare_dataset, gpu_info, check_gpu, resolve_weights, make_smoke_subset, get_profile
  2. Training           : train_run (batch-halving on OOM), resume_run, list_runs
  3. experiments.csv    : record_experiment / read_experiment_table (Essa's `experiments` module لو موجود، وإلا fallback مكتوب هنا بنفس الـ schema)
  4. Model selection    : select_best  (val فقط — ممنوع test)
  5. Curves + diagnosis : plot_training_curves, diagnose_training
  6. Class imbalance    : IMBALANCE_OPTIONS, AUG_PRESETS, repeat_factor_table, build_rfs_dataset  (+ small_object_report, read_insights)

ملاحظات ثابتة:
  * seed = 42 دايمًا، deterministic=True (ultralytics default؛ ممكن يبطّأ شوية).
  * test split ما بتتقراش هنا خالص. أعمدة test_* في experiments.csv بتتملى من Essa (02B) بس.
  * على Windows: workers=0 (multiprocessing dataloader بيعلّق/بيكسر مع المسارات العربي + spawn).
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED = 42

# ----- baseline المتفق عليه (spec: yolo11s, imgsz 640, batch 16) + epochs/patience بقرارنا (انظر اللوج) -----
BASELINE = dict(model="yolo11s.pt", imgsz=640, batch=16, epochs=50, patience=10)

# schema experiments.csv (متفق عليه مع Essa)
EXPERIMENT_COLUMNS = ["run_name", "model", "imgsz", "batch", "epochs", "patience", "aug_notes", "imbalance_notes", "seed",
                      "best_epoch", "val_precision", "val_recall", "val_map50", "val_map50_95", "test_map50",
                      "test_map50_95", "weights_path", "notes"]

# مفاتيح بيديرها train_run بنفسه — ممنوع تتمرّر في **hyp
_MANAGED_KEYS = {"data", "project", "name", "exist_ok", "seed", "deterministic", "device", "workers", "save_period",
                 "resume", "epochs", "imgsz", "batch", "patience", "model", "pretrained"}


class SimulatedDisconnect(Exception):
    """بيتستخدم في smoke test بس: بيحاكي إن الـ Colab session اتقطعت بعد N epochs (لإثبات إن resume شغال)."""


# =====================================================================================================================
# 1) Dataset + GPU + weights + smoke subset
# =====================================================================================================================
def _count_files(d: Path, pattern: str = "*") -> int:
    return sum(1 for _ in d.glob(pattern)) if d.exists() else 0


def _write_data_yaml(dataset_dir: Path, names: dict[int, str]) -> Path:
    """نفس عقد Hady (`export_dataset.write_data_yaml`): path مطلق + train/val/test + nc + names. بنستخدم بتاعه لو اتستورد، وإلا نسخة مطابقة."""
    try:
        from export_dataset import write_data_yaml  # Hady
        return Path(write_data_yaml(dataset_dir, names))
    except Exception:  # pragma: no cover - fallback لو dependencies بتاعة Hady مش متاحة
        d = {"path": Path(dataset_dir).resolve().as_posix(), "train": "images/train", "val": "images/val",
             "test": "images/test", "nc": len(names), "names": {int(i): n for i, n in sorted(names.items())}}
        p = Path(dataset_dir) / "data.yaml"
        p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return p


def prepare_dataset(cfg: dict, force: bool = False) -> dict:
    """يفك dataset.zip -> dataset_dir (بس لو مش موجود) ويعيد توليد data.yaml بحيث path = dataset_dir الفعلي.

    - الفك بيتم في فولدر مؤقت جنب الهدف ثم rename، فلو الـ session اتقطعت في النص ما يفضلش dataset نص-مفكوك.
    - بيرجّع dict: data_yaml, dataset_dir, counts (images/labels لكل split).
    """
    P = cfg["paths"]
    ds = Path(P["dataset_dir"])
    zp = Path(P["dataset_zip"]) if P.get("dataset_zip") else None
    has = _count_files(ds / "images" / "train", "*.jpg") > 0
    if force and has and zp and zp.exists():
        shutil.rmtree(ds)   # ده output بتاعنا (نسخة /content) مش المصدر
        has = False
    if has:
        print(f"[dataset] موجود بالفعل في {ds} — skip unzip")
    else:
        if zp is None or not zp.exists():
            raise FileNotFoundError(f"مفيش dataset ولا dataset.zip ({zp}). شغّل 01_Hady الأول.")
        tmp = ds.parent / (ds.name + "_unzip_tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        t0 = time.time()
        print(f"[dataset] unzip {zp} -> {ds} ...")
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(tmp)
        if ds.exists():
            shutil.rmtree(ds)
        tmp.rename(ds)
        print(f"[dataset] unzip تم في {time.time() - t0:.1f}s")
    from common import class_names
    yaml_path = _write_data_yaml(ds, class_names(cfg))
    counts = {}
    for sp in ("train", "val", "test"):
        counts[sp] = {"images": _count_files(ds / "images" / sp), "labels": _count_files(ds / "labels" / sp, "*.txt")}
        assert counts[sp]["images"] == counts[sp]["labels"], f"عدد الصور != عدد الـ labels في {sp}: {counts[sp]}"
    print("[dataset] data.yaml ->", yaml_path, "|", counts)
    return {"data_yaml": yaml_path, "dataset_dir": ds, "counts": counts}


def gpu_info() -> dict:
    """معلومات GPU (من غير ما يرمي error لو torch/CUDA مش موجود)."""
    info = {"cuda": False, "name": None, "mem_gb": None, "is_t4": False}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(cuda=True, name=p.name, mem_gb=round(p.total_memory / 1e9, 1), is_t4="T4" in p.name)
    except Exception as e:  # pragma: no cover
        info["error"] = str(e)
    return info


def check_gpu(cfg: dict, require_t4: bool = True) -> dict:
    """على Colab: بيوقف برسالة واضحة لو مفيش GPU (أو مش T4 لو require_t4). محليًا (mode=local): بيطبع بس ومابيوقفش (smoke على CPU)."""
    info = gpu_info()
    print("GPU info:", info)
    if cfg["mode"] == "local":
        print("mode=local -> smoke test على CPU (التدريب الكامل مش بيتشغّل محليًا).")
        return info
    if not info["cuda"]:
        raise RuntimeError("مفيش GPU! من القائمة: Runtime → Change runtime type → Hardware accelerator = T4 GPU ثم Save وشغّل من الأول (Restart session).")
    if require_t4 and not info["is_t4"]:
        raise RuntimeError(f"الـ GPU الحالي هو {info['name']} مش T4. الأوقات في الجدول مقدّرة لـ T4؛ لو عايز تكمّل بـ GPU تاني خلّي require_t4=False.")
    return info


def resolve_weights(cfg: dict, name: str) -> str:
    """يرجّع مسار ملف الـ pretrained weights. بيدوّر في models/pretrained و models؛ لو مش موجود بيحمّله من Ultralytics لـ models/pretrained
    (على Colab = Drive فمش بيتحمّل تاني في الـ session الجاية). لو name مسار موجود فعلًا بيرجّعه زي ما هو."""
    if Path(name).exists():
        return str(Path(name))
    models = Path(cfg["paths"]["models"])
    for cand in (models / "pretrained" / name, models / name):
        if cand.exists():
            return str(cand)
    dest = models / "pretrained" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics.utils.downloads import attempt_download_asset
    got = attempt_download_asset(str(dest))
    if not Path(got).exists():
        raise FileNotFoundError(f"ماقدرتش أجيب {name} (مفيش نت؟). حطّه يدويًا في {dest}")
    return str(got)


def _read_label_rows(label_file: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for ln in label_file.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) == 5:
            rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def make_smoke_subset(cfg: dict, n_train: int = 24, n_val: int = 8, out_dir: str | os.PathLike | None = None,
                      seed: int = SEED) -> Path:
    """يعمل dataset صغير جدًا (copy) من dataset_dir: n_train صورة train + n_val صورة val (مفيش test) + data.yaml.
    الاختيار seeded وبيحاول يغطي الـ 7 classes في الـ train لو أمكن. بيرجّع مسار data.yaml بتاع الـ subset."""
    from common import class_names
    P = cfg["paths"]
    src = Path(P["dataset_dir"])
    out = Path(out_dir) if out_dir else Path(P["data_work"]) / "omar_smoke_dataset"
    if out.exists():
        shutil.rmtree(out)  # output بتاعي
    rng = random.Random(seed)
    for sp, n in (("train", n_train), ("val", n_val)):
        imgs = sorted((src / "images" / sp).glob("*.jpg"))
        rng.shuffle(imgs)
        lab = {i: set(c for c, *_ in _read_label_rows(src / "labels" / sp / (i.stem + ".txt"))) for i in imgs}
        picked, covered = [], set()
        for i in imgs:                      # greedy: صورة بتضيف class جديد الأول
            if len(picked) >= n:
                break
            if lab[i] - covered:
                picked.append(i)
                covered |= lab[i]
        for i in imgs:                      # كمّل لحد n
            if len(picked) >= n:
                break
            if i not in picked:
                picked.append(i)
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
        for i in picked:
            shutil.copyfile(i, out / "images" / sp / i.name)
            shutil.copyfile(src / "labels" / sp / (i.stem + ".txt"), out / "labels" / sp / (i.stem + ".txt"))
    names = class_names(cfg)
    d = {"path": out.resolve().as_posix(), "train": "images/train", "val": "images/val", "nc": len(names),
         "names": {int(i): n for i, n in sorted(names.items())}}
    p = out / "data.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


@dataclass
class Profile:
    """بيفصل الـ full run (Colab/T4) عن الـ smoke (محلي/CPU) عشان الـ notebook يبقى واحد.

    full : القيم الاسمية زي ما هي، data.yaml الحقيقي.
    smoke: imgsz صغير، epochs=1، subset صغير، CPU، workers=0، نماذج أصغر، أسماء الـ runs بتبدأ بـ smoke_ وبتتعلّم SMOKE في notes.
    """
    cfg: dict
    smoke: bool
    data_yaml: Path
    device: str | int
    workers: int
    prefix: str = ""
    n_train: int = 0
    n_val: int = 0
    info: dict = field(default_factory=dict)

    _MODEL_MAP = {"yolo11s.pt": "yolo11n.pt", "yolo11m.pt": "yolo11s.pt", "yolo11n.pt": "yolo11n.pt"}
    _IMGSZ_MAP = {640: 320, 1024: 416}

    def name(self, base: str) -> str:
        return f"{self.prefix}{base}"

    def adapt(self, **kw) -> dict:
        """بياخد المعاملات الاسمية (model/imgsz/batch/epochs/patience/..) ويرجّع المعاملات الفعلية (نفسها في full، مصغّرة في smoke)."""
        if not self.smoke:
            kw.setdefault("data_yaml", self.data_yaml)
            return kw
        out = dict(kw)
        m = out.get("model", BASELINE["model"])
        small = self._MODEL_MAP.get(m, "yolo11n.pt")
        try:
            resolve_weights(self.cfg, small)
        except Exception as e:  # مفيش نت للموديل الأكبر
            print(f"[smoke] مقدرتش أجيب {small} ({e}); هستخدم yolo11n.pt بدله")
            small = "yolo11n.pt"
        out["model"] = small
        out["imgsz"] = self._IMGSZ_MAP.get(out.get("imgsz", 640), 320)
        out["batch"] = min(out.get("batch", 8), 8)
        out["epochs"] = min(out.get("epochs", 1), 1)
        out["patience"] = 5
        out.update(data_yaml=self.data_yaml, device=self.device, workers=self.workers, save_period=-1, overwrite=True)
        out["notes"] = ("SMOKE TEST (subset %d/%d imgs, %s, CPU) — NOT a real result, نموذج %s بدل الاسمي. " % (
            self.n_train, self.n_val, "imgsz %s" % out["imgsz"], small)) + out.get("notes", "")
        return out

    def should_run(self, flags: dict, key: str) -> bool:
        """في smoke كل الخلايا بتتنفذ؛ على Colab بس اللي علامتها True."""
        return True if self.smoke else bool(flags.get(key, False))


def get_profile(cfg: dict, n_train: int = 24, n_val: int = 8) -> Profile:
    """mode=local -> smoke profile (بيبني subset)، mode=colab -> full profile (بيعمل prepare_dataset)."""
    if cfg["mode"] == "local":
        ds = prepare_dataset(cfg)
        yaml_path = make_smoke_subset(cfg, n_train, n_val)
        return Profile(cfg, True, yaml_path, "cpu", 0, prefix="smoke_", n_train=n_train, n_val=n_val, info=ds)
    ds = prepare_dataset(cfg)
    return Profile(cfg, False, Path(ds["data_yaml"]), 0, 2, prefix="", info=ds)


# =====================================================================================================================
# 3) experiments.csv  (Essa's module لو موجود)
# =====================================================================================================================
def _experiments_module():
    try:
        import experiments  # Essa
        if hasattr(experiments, "upsert_row") and hasattr(experiments, "read_experiments"):
            return experiments
    except ImportError:
        pass
    return None


def experiments_backend() -> str:
    return "experiments.py (Essa)" if _experiments_module() else "fallback محلي في train_utils (نفس الـ schema)"


def _csv_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["reports"]) / "csv" / "experiments.csv"


def _fallback_read(cfg: dict) -> pd.DataFrame:
    p = _csv_path(cfg)
    if not p.exists():
        return pd.DataFrame(columns=EXPERIMENT_COLUMNS)
    return pd.read_csv(p)


def _fallback_upsert(cfg: dict, run_name: str, **fields) -> pd.DataFrame:
    bad = set(fields) - set(EXPERIMENT_COLUMNS)
    if bad:
        raise ValueError(f"أعمدة مش في الـ schema: {bad}")
    df = _fallback_read(cfg)
    for c in EXPERIMENT_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    m = df["run_name"] == run_name
    if m.any():
        for k, v in fields.items():
            df.loc[m, k] = v
    else:
        df = pd.concat([df, pd.DataFrame([{"run_name": run_name, **fields}])], ignore_index=True)
    df = df[EXPERIMENT_COLUMNS]
    p = _csv_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8")
    return df


def record_experiment(cfg: dict, run_name: str, **fields):
    m = _experiments_module()
    if m is not None:
        return m.upsert_row(cfg, run_name, **fields)
    return _fallback_upsert(cfg, run_name, **fields)


def read_experiment_table(cfg: dict) -> pd.DataFrame:
    m = _experiments_module()
    if m is not None:
        return m.read_experiments(cfg)
    return _fallback_read(cfg)


# =====================================================================================================================
# 2) Training
# =====================================================================================================================
def runs_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["runs"])


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"


def _free_gpu():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _env_info() -> dict:
    import ultralytics
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "ultralytics": ultralytics.__version__}
    try:
        import torch
        info["torch"] = torch.__version__
    except ImportError:
        pass
    info["gpu"] = gpu_info()
    return info


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _write_json(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _results_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def _best_epoch(csv_path: Path) -> int | None:
    """الـ epoch (1-based) اللي فيه أعلى mAP50-95 على val — نفس معيار ultralytics لاختيار best.pt (fitness = mAP50-95 في 8.4)."""
    if not csv_path.exists():
        return None
    df = _results_df(csv_path)
    col = "metrics/mAP50-95(B)"
    if col not in df.columns or df[col].isna().all():
        return None
    return int(df.loc[df[col].idxmax(), "epoch"])


def _final_val(weights: Path, data_yaml: Path, imgsz: int, batch: int, device, workers: int, out_dir: Path) -> dict:
    """val صريح على الـ VAL split بس (split='val') بـ best.pt. ما بنقراش test."""
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, device=device,
                               workers=workers, plots=False, project=str(out_dir), name="final_val", exist_ok=True,
                               verbose=False, seed=SEED)
    per_class = {}
    try:
        for i, ci in enumerate(r.box.ap_class_index):
            per_class[str(r.names[int(ci)])] = {"map50_95": float(r.box.maps[int(ci)]), "map50": float(r.box.ap50[i])}
    except Exception:
        pass
    return {"val_precision": float(r.box.mp), "val_recall": float(r.box.mr), "val_map50": float(r.box.map50),
            "val_map50_95": float(r.box.map), "val_per_class": per_class}


def _finalize(cfg: dict, run_name: str, rdir: Path, meta: dict, batch_used: int) -> dict:
    """بعد التدريب: final val على VAL -> JSON + صف experiments.csv."""
    a = meta["args"]
    best = rdir / "weights" / "best.pt"
    if not best.exists():
        best = rdir / "weights" / "last.pt"
    res = _final_val(best, Path(a["data_yaml"]), a["imgsz"], batch_used, a["device"], a["workers"], rdir)
    be = _best_epoch(rdir / "results.csv")
    meta["status"] = "finished"
    meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["effective"]["batch_used"] = batch_used
    meta["results"] = {**res, "best_epoch": be, "weights_path": str(best)}
    _write_json(rdir / "hyperparameters.json", meta)
    note = a.get("notes", "")
    if meta["effective"].get("oom_events"):
        note += f" | OOM: batch {a['batch']}->{batch_used} ({len(meta['effective']['oom_events'])} halving)"
    record_experiment(cfg, run_name, model=a["model"], imgsz=a["imgsz"], batch=batch_used, epochs=a["epochs"],
                      patience=a["patience"], aug_notes=a.get("aug_notes", ""), imbalance_notes=a.get("imbalance_notes", ""),
                      seed=a["seed"], best_epoch=be, val_precision=round(res["val_precision"], 5),
                      val_recall=round(res["val_recall"], 5), val_map50=round(res["val_map50"], 5),
                      val_map50_95=round(res["val_map50_95"], 5), weights_path=str(best), notes=note.strip())
    return {"run_name": run_name, "run_dir": rdir, "status": "finished", "best_epoch": be, "weights": best,
            "batch_used": batch_used, **{k: res[k] for k in ("val_precision", "val_recall", "val_map50", "val_map50_95")}}


def _run_training_loop(cfg: dict, run_name: str, rdir: Path, meta: dict, start_batch: int, resume: bool,
                       simulate_after: int | None) -> int | None:
    """يشغّل YOLO.train مع halving للـ batch لو CUDA OOM. بيرجّع الـ batch المستخدم، أو None لو حصل SimulatedDisconnect."""
    from ultralytics import YOLO
    a = meta["args"]
    hyp = meta["hyp"]
    cur = start_batch
    while True:
        try:
            if resume or (rdir / "weights" / "last.pt").exists() and meta["effective"].get("oom_events"):
                # resume من آخر checkpoint (batch مسموح يتغيّر في resume)
                y = YOLO(str(rdir / "weights" / "last.pt"))
                kw = dict(resume=True, batch=cur, data=str(a["data_yaml"]), device=a["device"], workers=a["workers"])
            else:
                y = YOLO(resolve_weights(cfg, a["model"]))
                kw = dict(data=str(a["data_yaml"]), epochs=a["epochs"], imgsz=a["imgsz"], batch=cur, patience=a["patience"],
                          project=str(runs_dir(cfg)), name=run_name, exist_ok=True, seed=a["seed"],
                          deterministic=a["deterministic"], device=a["device"], workers=a["workers"],
                          save_period=a["save_period"], **hyp)
            if simulate_after:
                def _cb(trainer, n=simulate_after):
                    if trainer.epoch + 1 >= n:
                        raise SimulatedDisconnect(f"simulated Colab disconnect after epoch {trainer.epoch + 1}")
                y.add_callback("on_model_save", _cb)
            y.train(**kw)
            return cur
        except SimulatedDisconnect as e:
            print("[train_run]", e)
            meta["status"] = "interrupted"
            _write_json(rdir / "hyperparameters.json", meta)
            return None
        except Exception as e:
            if not _is_oom(e):
                meta["status"] = "failed"
                meta["error"] = f"{type(e).__name__}: {e}"[:2000]
                _write_json(rdir / "hyperparameters.json", meta)
                raise
            _free_gpu()
            if cur <= meta["effective"]["min_batch"]:
                meta["status"] = "failed"
                meta["error"] = f"OOM حتى batch={cur}"
                _write_json(rdir / "hyperparameters.json", meta)
                raise
            new = max(meta["effective"]["min_batch"], cur // 2)
            meta["effective"].setdefault("oom_events", []).append({"from": cur, "to": new, "time": time.strftime("%H:%M:%S")})
            print(f"[train_run] CUDA OOM عند batch={cur} -> هجرّب batch={new}")
            cur = new
            _write_json(rdir / "hyperparameters.json", meta)
            if not (rdir / "weights" / "last.pt").exists():  # لسه في أول epoch: ابدأ نضيف
                for child in rdir.iterdir():
                    if child.name != "hyperparameters.json":
                        shutil.rmtree(child) if child.is_dir() else child.unlink()
                resume = False
            else:
                resume = True


def train_run(cfg: dict, run_name: str, model: str = BASELINE["model"], imgsz: int = BASELINE["imgsz"],
              batch: int = BASELINE["batch"], epochs: int = BASELINE["epochs"], patience: int = BASELINE["patience"],
              *, data_yaml: str | os.PathLike | None = None, device=None, workers: int | None = None,
              save_period: int | None = None, seed: int = SEED, deterministic: bool = True,
              aug_notes: str = "", imbalance_notes: str = "", notes: str = "", overwrite: bool = False,
              skip_if_done: bool = True, min_batch: int = 2, _simulate_disconnect_after: int | None = None, **hyp) -> dict:
    """تدريب run واحد + تسجيل كل حاجة.

    - project = runs/ (Drive على Colab)، name = run_name. seed ثابت 42، deterministic=True.
    - batch بيتنصّف أوتوماتيك عند CUDA OOM (لحد min_batch). ملحوظة: ultralytics 8.4 نفسه بيعمل auto-reduce في أول epoch (3 محاولات)؛
      ده عندنا طبقة إضافية تغطي أي epoch (لو في النص بيعمل resume من last.pt بالـ batch الأصغر).
    - **hyp = أي hyperparameter من ultralytics (cls=, mosaic=, mixup=, hsv_v=, fliplr=, lr0=, ...) واتحقق إنه اسم صحيح.
    - بيكتب runs/<run_name>/hyperparameters.json (كل المعاملات + env + OOM events + النتائج) وصف في experiments.csv.
      val_* من final val صريح على split='val' بـ best.pt. test ما بيتقراش.
    - لو الـ run موجود ومخلّص (status=finished) و skip_if_done -> بيرجّع نتيجته من غير تدريب؛ لو موجود ومش مخلّص -> يطلب resume_run؛ overwrite=True بيمسحه.
    - _simulate_disconnect_after: للـ smoke test بس.
    """
    from ultralytics.cfg import get_cfg  # noqa: F401  (يتأكد إن ultralytics شغال)
    from ultralytics.utils import DEFAULT_CFG_DICT
    bad = [k for k in hyp if k not in DEFAULT_CFG_DICT]
    if bad:
        raise ValueError(f"hyperparameters مش موجودة في ultralytics: {bad}")
    clash = [k for k in hyp if k in _MANAGED_KEYS]
    if clash:
        raise ValueError(f"المفاتيح دي بيديرها train_run: {clash}")
    rdir = runs_dir(cfg) / run_name
    jpath = rdir / "hyperparameters.json"
    if rdir.exists():
        old = _read_json(jpath)
        if overwrite:
            assert runs_dir(cfg).resolve() in rdir.resolve().parents, "مش هامسح خارج runs/"
            shutil.rmtree(rdir)
        elif old.get("status") == "finished" and skip_if_done:
            print(f"[train_run] '{run_name}' خلص قبل كده -> skip (استخدم overwrite=True لإعادة التدريب)")
            r = old["results"]
            return {"run_name": run_name, "run_dir": rdir, "status": "finished", "skipped": True, "best_epoch": r["best_epoch"],
                    "weights": Path(r["weights_path"]), "batch_used": old["effective"]["batch_used"],
                    **{k: r[k] for k in ("val_precision", "val_recall", "val_map50", "val_map50_95")}}
        else:
            raise FileExistsError(f"'{run_name}' موجود وحالته {old.get('status', '?')}. لو الـ session اتقطعت استخدم resume_run(cfg, '{run_name}')، "
                                  f"أو اختار اسم جديد، أو overwrite=True.")
    if data_yaml is None:
        data_yaml = Path(cfg["paths"]["dataset_dir"]) / "data.yaml"
    if device is None:
        device = 0 if gpu_info()["cuda"] else "cpu"
    if workers is None:
        workers = 0 if os.name == "nt" else (2 if cfg["mode"] == "colab" else 4)
    if save_period is None:
        save_period = 10 if epochs >= 20 else -1
    meta = {
        "run_name": run_name, "status": "running", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": cfg["mode"],
        "args": {"model": model, "imgsz": imgsz, "batch": batch, "epochs": epochs, "patience": patience, "seed": seed,
                 "deterministic": deterministic, "device": device, "workers": workers, "save_period": save_period,
                 "data_yaml": str(data_yaml), "aug_notes": aug_notes, "imbalance_notes": imbalance_notes, "notes": notes},
        "hyp": hyp, "effective": {"min_batch": min_batch, "oom_events": []}, "env": _env_info(), "resumes": [],
    }
    rdir.mkdir(parents=True, exist_ok=True)
    _write_json(jpath, meta)
    record_experiment(cfg, run_name, model=model, imgsz=imgsz, batch=batch, epochs=epochs, patience=patience,
                      aug_notes=aug_notes, imbalance_notes=imbalance_notes, seed=seed,
                      notes=(notes + " | RUNNING (لسه مخلّصش)").strip(" |"))
    t0 = time.time()
    used = _run_training_loop(cfg, run_name, rdir, meta, batch, resume=False, simulate_after=_simulate_disconnect_after)
    meta["duration_s"] = round(time.time() - t0, 1)
    if used is None:
        _write_json(jpath, meta)  # status=interrupted + مدة الجزء اللي اتنفّذ
        return {"run_name": run_name, "run_dir": rdir, "status": "interrupted", "duration_s": meta["duration_s"]}
    out = _finalize(cfg, run_name, rdir, meta, used)
    out["duration_s"] = meta["duration_s"]
    return out


def resume_run(cfg: dict, run_name: str, data_yaml: str | os.PathLike | None = None, batch: int | None = None) -> dict:
    """يكمّل run اتقطع: YOLO('.../weights/last.pt').train(resume=True). بعد prepare_dataset (الداتا لازم تكون مفكوكة).
    ultralytics بيسمح بتغيير batch/data/device/workers وقت الـ resume؛ باقي المعاملات من الـ checkpoint."""
    rdir = runs_dir(cfg) / run_name
    last = rdir / "weights" / "last.pt"
    if not last.exists():
        raise FileNotFoundError(f"مفيش {last}. الـ run ده ماوصلش لأول checkpoint — ابدأه من الأول بـ train_run.")
    meta = _read_json(rdir / "hyperparameters.json")
    if not meta:
        raise FileNotFoundError(f"{rdir}/hyperparameters.json مش موجود — الـ run ده مش اتعمل بـ train_run.")
    if meta.get("status") == "finished":
        print(f"[resume_run] '{run_name}' خلص بالفعل — مفيش حاجة تتكمّل.")
        return {"run_name": run_name, "status": "finished", "skipped": True}
    if data_yaml is not None:
        meta["args"]["data_yaml"] = str(data_yaml)
    start_batch = int(batch or meta["effective"].get("batch_used") or meta["args"]["batch"])
    if meta["effective"].get("oom_events"):
        start_batch = min(start_batch, meta["effective"]["oom_events"][-1]["to"])
    meta["status"] = "running"
    meta["resumes"].append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "batch": start_batch})
    _write_json(rdir / "hyperparameters.json", meta)
    t0 = time.time()
    used = _run_training_loop(cfg, run_name, rdir, meta, start_batch, resume=True, simulate_after=None)
    meta["duration_s"] = round(meta.get("duration_s", 0) + time.time() - t0, 1)
    out = _finalize(cfg, run_name, rdir, meta, used)
    out["duration_s"] = meta["duration_s"]
    return out


def list_runs(cfg: dict) -> pd.DataFrame:
    """جدول سريع بالـ runs الموجودة وحالتها وعدد epochs اللي خلصت (لتحديد إيه اللي محتاج resume)."""
    rows = []
    rd = runs_dir(cfg)
    for d in sorted(p for p in rd.glob("*") if (p / "hyperparameters.json").exists()):
        m = _read_json(d / "hyperparameters.json")
        n = len(_results_df(d / "results.csv")) if (d / "results.csv").exists() else 0
        rows.append({"run_name": d.name, "status": m.get("status"), "epochs_done": n, "epochs_planned": m["args"]["epochs"],
                     "has_last_pt": (d / "weights" / "last.pt").exists()})
    return pd.DataFrame(rows, columns=["run_name", "status", "epochs_done", "epochs_planned", "has_last_pt"])


# =====================================================================================================================
# 4) Model selection — val ONLY
# =====================================================================================================================
SELECTION_RATIONALE = (
    "الاختيار بـ val فقط. السبب: الـ val بيتستخدم أصلًا أثناء التدريب/اختيار الـ hyperparameters، فاستخدامه للمقارنة بين الـ runs "
    "مقبول (ومتوقع)؛ أما الـ test فهو الامتحان النهائي اللي بيتفتح مرة واحدة بس (Essa في 02B) على الموديل اللي اتختار — "
    "لو اخترنا بيه كمان، الـ test بيتحوّل لـ val تاني وأرقامه بتبقى متفائلة (selection bias / leakage). "
    "المعيار الأساسي mAP50-95 (متوسط mAP على IoU من 0.5 لـ 0.95): أصرم من mAP50 لأنه بيكافئ دقة التحديد مش بس 'لقيت الضرر تقريبًا'، "
    "وهو نفسه اللي ultralytics بيختار بيه best.pt جوه كل run (fitness)، وأقل تشبّعًا من mAP50. "
    "tie-break: mAP50 ثم recall. لو الفرق بين أول اتنين < 0.005 mAP50-95 بنقول إنه ضمن الضوضاء (val ~2k صورة) وبنفضّل الأبسط/الأسرع يدويًا."
)


def select_best(cfg: dict, include_smoke: bool = False, metric: str = "val_map50_95", tie_margin: float = 0.005,
                dest: str | os.PathLike | None = None) -> dict:
    """يختار أحسن run من experiments.csv بأعمدة val_* فقط وينسخ weights لـ models/best.pt (+ best_selection.json).
    - metric لازم يبدأ بـ val_ (ممنوع test_*).
    - runs اللي notes فيها SMOKE بتتستبعد إلا لو include_smoke=True (محليًا بس للاختبار)."""
    if not metric.startswith("val_"):
        raise ValueError("select_best بيقبل أعمدة val_* بس — الـ test ممنوع في الاختيار.")
    df = read_experiment_table(cfg).copy()
    if df.empty:
        raise RuntimeError("experiments.csv فاضي — مفيش runs نختار منها.")
    for c in ("val_precision", "val_recall", "val_map50", "val_map50_95"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["notes"] = df.get("notes", "").fillna("").astype(str)
    cand = df[df[metric].notna() & df["weights_path"].notna()].copy()
    cand = cand[cand["weights_path"].apply(lambda p: Path(str(p)).exists())]
    # صفوف الـ stock/untrained (Essa's pipeline test) مش موديلات متدربة على الداتا بتاعتنا -> دايمًا بره الاختيار
    cand = cand[~(cand["run_name"].astype(str).str.lower().str.startswith("stock") | cand["notes"].str.contains("STOCK"))]
    if not include_smoke:
        cand = cand[~cand["notes"].str.contains("SMOKE")]
    if cand.empty:
        raise RuntimeError("مفيش run مكتمل (val metrics + weights موجودة) صالح للاختيار.")
    cand = cand.sort_values([metric, "val_map50", "val_recall"], ascending=False, kind="stable").reset_index(drop=True)
    top = cand.iloc[0]
    dst = Path(dest) if dest else Path(cfg["paths"]["models"]) / "best.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(top["weights_path"]), dst)
    close = len(cand) > 1 and (cand.loc[0, metric] - cand.loc[1, metric]) < tie_margin
    sel = {"selected_run": top["run_name"], "metric": metric, "value": float(top[metric]), "weights_src": str(top["weights_path"]),
           "best_pt": str(dst), "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"), "used_columns": "val_* only (test never read)",
           "smoke": bool(include_smoke and "SMOKE" in str(top["notes"])),
           "within_noise_of_second": bool(close), "rationale": SELECTION_RATIONALE,
           "ranking": cand[["run_name", "model", "imgsz", "val_precision", "val_recall", "val_map50", "val_map50_95"]].to_dict("records")}
    _write_json(dst.parent / "best_selection.json", sel)
    return {"selected": sel, "table": cand[["run_name", "model", "imgsz", "batch", "best_epoch", "val_precision", "val_recall",
                                           "val_map50", "val_map50_95"]], "best_pt": dst, "within_noise": bool(close)}


# =====================================================================================================================
# 5) Curves + automatic diagnosis
# =====================================================================================================================
def _loss_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    return [f"{prefix}/box_loss", f"{prefix}/cls_loss", f"{prefix}/dfl_loss"]


def plot_training_curves(results_csv: str | os.PathLike, out_png: str | os.PathLike, title: str = "") -> Path:
    """results.csv -> صورة واحدة: box/cls/dfl loss (train مقابل val) + mAP50 / mAP50-95 + precision/recall."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = _results_df(Path(results_csv))
    x = df["epoch"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for a, k in zip(ax.flat[:3], ("box_loss", "cls_loss", "dfl_loss")):
        a.plot(x, df[f"train/{k}"], "o-", label="train", ms=3)
        a.plot(x, df[f"val/{k}"], "s--", label="val", ms=3)
        a.set_title(k)
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=.3)
    a = ax.flat[3]
    a.plot(x, df["metrics/mAP50(B)"], "o-", label="mAP50", ms=3)
    a.plot(x, df["metrics/mAP50-95(B)"], "s-", label="mAP50-95", ms=3)
    be = df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"]
    a.axvline(be, color="gray", ls=":", label=f"best epoch={int(be)}")
    a.set_title("val mAP")
    a.set_xlabel("epoch")
    a.legend()
    a.grid(alpha=.3)
    a = ax.flat[4]
    a.plot(x, df["metrics/precision(B)"], "o-", label="precision", ms=3)
    a.plot(x, df["metrics/recall(B)"], "s-", label="recall", ms=3)
    a.set_title("val precision / recall")
    a.set_xlabel("epoch")
    a.legend()
    a.grid(alpha=.3)
    a = ax.flat[5]
    tl = df[_loss_cols(df, "train")].sum(axis=1)
    vl = df[_loss_cols(df, "val")].sum(axis=1)
    a.plot(x, tl, "o-", label="train total", ms=3)
    a.plot(x, vl, "s--", label="val total", ms=3)
    a.set_title("total loss (box+cls+dfl, unweighted sum)")
    a.set_xlabel("epoch")
    a.legend()
    a.grid(alpha=.3)
    fig.suptitle(title or Path(results_csv).parent.name)
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def diagnose_training(results_csv: str | os.PathLike, epochs_planned: int | None = None, patience: int | None = None) -> dict:
    """تشخيص نصي أوتوماتيك من المنحنيات الفعلية. كلها heuristics (مش إثبات) والصياغة شرطية بالأرقام.
    الحدود: val loss ارتفع >=5% من أدنى قيمة بعد >=3 epochs من القاع وtrain loss لسه بينزل => إشارة overfitting؛
    mAP لسه بيزيد في آخر epochs وأحسن epoch قرب النهاية => غالبًا under-trained؛ تحسّن < 0.005 في آخر 10 epochs => plateau."""
    df = _results_df(Path(results_csv))
    n = len(df)
    out = {"n_epochs": n, "findings": [], "flags": {}}
    F = out["findings"]
    if n < 5:
        F.append(f"الـ run فيه {n} epoch بس — ده قصير جدًا لأي حكم على overfitting أو underfitting؛ المنحنيات هنا بتثبت إن الـ pipeline بيشتغل مش أكتر. "
                 "(الاستنتاجات الحقيقية بتتحدد من الـ run الكامل على Colab.)")
        out["text"] = "\n".join("- " + f for f in F)
        out["flags"]["too_short"] = True
        return out
    ep = df["epoch"].to_numpy()
    tl = df[_loss_cols(df, "train")].sum(axis=1).to_numpy()
    vl = df[_loss_cols(df, "val")].sum(axis=1).to_numpy()
    m = df["metrics/mAP50-95(B)"].to_numpy()
    m50 = df["metrics/mAP50(B)"].to_numpy()
    bi = int(np.nanargmax(m))
    best_ep, last_ep = int(ep[bi]), int(ep[-1])
    vmin_i = int(np.nanargmin(vl))
    rise = (vl[-1] - vl[vmin_i]) / vl[vmin_i]
    train_change = (tl[-1] - tl[vmin_i]) / tl[vmin_i] if vmin_i < n - 1 else 0.0
    # --- overfitting ---
    over = (n - 1 - vmin_i) >= 3 and rise >= 0.05 and tl[-1] < tl[vmin_i]
    out["flags"]["overfitting_signal"] = bool(over)
    if over:
        F.append(f"احتمال overfitting: الـ val loss الكلي وصل لأدنى قيمة عند epoch {int(ep[vmin_i])} ({vl[vmin_i]:.3f}) وبعدها ارتفع {rise * 100:.1f}% لـ {vl[-1]:.3f} "
                 f"في نفس الوقت اللي الـ train loss نزل {abs(train_change) * 100:.1f}% — يعني الموديل بيحسّن حفظ الـ train على حساب الـ val. "
                 f"(mAP50-95 كان في أعلى قيمة عند epoch {best_ep}: {m[bi]:.3f}، وآخر قيمة {m[-1]:.3f}.) الـ best.pt بيمسك أحسن epoch فمش خسارة، بس ده معناه إن epochs زيادة مش هتفيد.")
    else:
        F.append(f"مفيش إشارة واضحة لـ overfitting من الـ loss: الـ val loss الكلي أدنى قيمة {vl[vmin_i]:.3f} عند epoch {int(ep[vmin_i])}، وآخر قيمة {vl[-1]:.3f} "
                 f"(فرق {rise * 100:.1f}%، العتبة بتاعتنا 5% بعد >=3 epochs من القاع). ده مش إثبات إن مفيش overfitting، بس الـ curves الحالية مش بتوضّحه.")
    # --- gap ---
    gap = vl[-1] / tl[-1]
    out["flags"]["val_over_train_loss_ratio"] = float(gap)
    if gap > 1.3:
        F.append(f"نسبة val/train loss في آخر epoch = {gap:.2f} (>1.3): فيه فجوة تعميم ملحوظة. (تنبيه: الـ train loss بيتحسب مع augmentation/mosaic، فالمقارنة تقريبية.)")
    else:
        F.append(f"نسبة val/train loss في آخر epoch = {gap:.2f}: الفجوة مش كبيرة. (تنبيه: الـ train loss محسوب مع augmentation/mosaic فبيبقى أعلى من الطبيعي، فرقم أقل من 1 أو قريب منه مش غريب.)")
    # --- still learning / underfit ---
    k = min(5, n - 1)
    slope_m = (m[-1] - m[-1 - k]) / k
    still = best_ep >= last_ep - 2 and slope_m > 0
    out["flags"]["still_improving"] = bool(still)
    if still:
        stopped = "" if not epochs_planned or n < epochs_planned else f" والـ run وقف عند حد الـ epochs المخطط ({epochs_planned})"
        F.append(f"mAP50-95 لسه بيتحسّن في آخر {k} epochs (+{slope_m * 100:.2f} نقطة/epoch تقريبًا) وأحسن epoch هو {best_ep} من {last_ep}{stopped} — "
                 "ده بيرجّح إن الموديل under-trained (لسه ماوصلش لـ plateau)، وإن epochs أكتر أو resume بـ epochs أعلى ممكن يفيد. لو الـ loss الاتنين لسه بينزلوا فده نفس الاتجاه (underfitting من قلة التدريب مش من قلة سعة الموديل).")
    # --- plateau ---
    if n >= 10:
        gain10 = float(np.nanmax(m[-10:]) - np.nanmax(m[:-10])) if n > 10 else float("nan")
        if n > 10 and gain10 < 0.005:
            F.append(f"plateau: أحسن mAP50-95 في آخر 10 epochs اتحسّن بـ {gain10 * 100:.2f} نقطة بس عن أحسن قيمة قبلها (<0.5 نقطة) — الموديل وصل تقريبًا لأقصى ما يقدر عليه بالإعدادات دي.")
            out["flags"]["plateau"] = True
    # --- absolute level ---
    if m[bi] < 0.2 and not over:
        F.append(f"أحسن mAP50-95 = {m[bi]:.3f} (<0.2 — عتبة heuristic مني): لو ده run كامل مش smoke، ده مستوى منخفض ويحتمل underfitting حقيقي "
                 "(موديل صغير، imgsz صغير على أجسام صغيرة، أو داتا/labels صعبة) — قارن بالـ experiments (model m / imgsz 1024).")
        out["flags"]["low_absolute"] = True
    # --- early stopping ---
    if patience and epochs_planned and n < epochs_planned and (last_ep - best_ep) >= patience:
        F.append(f"early stopping اشتغل: أحسن epoch {best_ep} وبعده {last_ep - best_ep} epochs من غير تحسّن (patience={patience}) فوقف عند {last_ep} من {epochs_planned}.")
    elif epochs_planned and n < epochs_planned:
        F.append(f"الـ run خلّص {n} من {epochs_planned} epochs (مش بسبب patience واضح) — لو ده مش مقصود شوف resume_run.")
    F.append(f"أحسن val mAP50-95 = {m[bi]:.4f} (mAP50 في نفس الـ epoch = {m50[bi]:.4f}) عند epoch {best_ep}.")
    out["text"] = "\n".join("- " + f for f in F)
    return out


def curves_and_diagnosis(cfg: dict, run_name: str, out_dir: str | os.PathLike | None = None) -> dict:
    """بيرسم curves الـ run (PNG في reports/charts/) ويطلّع التشخيص النصي بناءً على epochs/patience المسجّلين في hyperparameters.json."""
    rdir = runs_dir(cfg) / run_name
    meta = _read_json(rdir / "hyperparameters.json")
    a = meta.get("args", {})
    out = Path(out_dir) if out_dir else Path(cfg["paths"]["reports"]) / "charts"
    png = plot_training_curves(rdir / "results.csv", out / f"training_curves_{run_name}.png", title=run_name)
    diag = diagnose_training(rdir / "results.csv", a.get("epochs"), a.get("patience"))
    return {"png": png, "diagnosis": diag}


# =====================================================================================================================
# 6) Class imbalance + augmentation options (clearly separated; كل واحد = تجربة مستقلة بتغيير واحد)
# =====================================================================================================================
# ---- Option A: loss-level ---------------------------------------------------------------------------------------
IMBALANCE_OPTIONS = {
    "cls_gain": {
        "hyp": {"cls": 1.0},
        "imbalance_notes": "cls loss gain 0.5->1.0 (ينفع كـ 'وزن أكبر لـ classification loss' عمومًا؛ مش per-class weighting — ultralytics ما فيهوش class weights في الـ loss)",
        "explain": "بيضاعف وزن classification loss مقابل box/dfl. ده بيدّي الـ rare classes إشارة تعلّم أقوى بس بيدّيها لكل الـ classes (scratch كمان)، فتأثيره على الـ imbalance غير مباشر. مش بديل لـ resampling.",
    },
    # Option B (repeat factor sampling) = build_rfs_dataset() تحت — data-level، مش hyperparameter.
}
# ---- Augmentation presets (تجربة c): كل preset = عائلة تغيير واحدة ------------------------------------------------
AUG_PRESETS = {
    "photometric": {"hyp": {"hsv_h": 0.02, "hsv_s": 0.8, "hsv_v": 0.6},
                    "aug_notes": "hsv_h .015->.02, hsv_s .7->.8, hsv_v .4->.6 (إضاءة/لون أكتر تنوعًا: صور ضلمة/لامعة/ألوان عربيات مختلفة)"},
    "geometric": {"hyp": {"scale": 0.7, "translate": 0.2},
                  "aug_notes": "scale .5->.7, translate .1->.2 (اختلاف مسافة التصوير: العطب ممكن يبان صغير أو قريب جدًا)"},
    "mixup": {"hyp": {"mixup": 0.15},
              "aug_notes": "mixup 0->0.15 (دمج صورتين: regularization؛ ممكن يضر لو الأضرار الصغيرة بتضيع تحت الصورة التانية)"},
}
AUG_DEFAULT_NOTES = ("defaults: mosaic=1.0 (آخر 10 epochs off عبر close_mosaic)، hsv .015/.7/.4، fliplr=0.5، flipud=0، scale=.5، translate=.1، mixup=0")
FLIP_CAVEAT = (
    "fliplr=0.5 مناسب هنا: الـ classes بتوصف نوع الضرر (scratch/dent/...) مش اتجاهه، فالـ label مش بيتغير لو الصورة اتعكست أفقيًا. "
    "التحفّظ: لو أضفنا لاحقًا classes بتفرّق يمين/شمال (مثلًا left_headlamp/right_headlamp) أو عندنا نصوص/شعارات اتجاهها مهم، "
    "الـ flip هيبوّظ الـ label أو يخلق صور غير واقعية — وقتها نقفله (fliplr=0). flipud=0 صح (العربيات مش بتتقلب). "
    "copy_paste مش بنستخدمه: ultralytics بيحتاج polygon labels (segments) وإحنا في detection بـ boxes بس، فمالوش تأثير (متاح فقط في مسار YOLO11-seg الاختياري)."
)


def repeat_factor_table(cfg: dict, split: str = "train", threshold: float = 0.25, max_repeat: float = 3.0,
                        dataset_dir: str | os.PathLike | None = None) -> dict:
    """Repeat Factor Sampling (LVIS, Gupta et al. 2019) على مستوى الصورة.
        f_c = نسبة صور الـ split اللي فيها class c ؛  r_c = max(1, sqrt(t / f_c)) ؛  r_img = max(r_c لكل class في الصورة) (مقصوص بـ max_repeat).
    بيرجّع: per_class (f_c, r_c, instances قبل/بعد التقريب)، per_image (image, r_img)."""
    ds = Path(dataset_dir or cfg["paths"]["dataset_dir"])
    labs = sorted((ds / "labels" / split).glob("*.txt"))
    per_img = {}
    for lf in labs:
        per_img[lf.stem] = _read_label_rows(lf)
    n_img = len(per_img)
    from common import class_names
    names = class_names(cfg)
    img_has = {c: sum(1 for rows in per_img.values() if any(r[0] == c for r in rows)) for c in names}
    f = {c: img_has[c] / n_img for c in names}
    r_c = {c: (max(1.0, math.sqrt(threshold / f[c])) if f[c] > 0 else 1.0) for c in names}
    r_img = {}
    for stem, rows in per_img.items():
        cs = {r[0] for r in rows}
        r_img[stem] = min(max_repeat, max([r_c[c] for c in cs], default=1.0))
    return {"n_images": n_img, "f_c": f, "r_c": r_c, "r_img": r_img, "per_img": per_img, "names": names, "threshold": threshold}


def build_rfs_dataset(cfg: dict, threshold: float = 0.25, max_repeat: float = 3.0, seed: int = SEED,
                      out_dir: str | os.PathLike | None = None, dataset_dir: str | os.PathLike | None = None) -> dict:
    """Option B (data-level): يبني train list فيها صور الـ rare classes متكررة (image-level repeat) من غير ما ننسخ ملفات:
    ملف txt فيه مسارات الصور (المسار الواحد ممكن يتكرر)، و data.yaml جديد بيشاور عليه. val/test زي ما هما بالظبط (مفيش repeat ولا تغيير).
    التكرار الكسري بيتحوّل لعدد صحيح بـ stochastic rounding (seeded): r=1.5 -> نسخة أو اتنين باحتمال 50/50."""
    ds = Path(dataset_dir or cfg["paths"]["dataset_dir"])
    t = repeat_factor_table(cfg, "train", threshold, max_repeat, ds)
    rng = random.Random(seed)
    out = Path(out_dir) if out_dir else Path(cfg["paths"]["data_work"]) / "omar_rfs"
    out.mkdir(parents=True, exist_ok=True)
    lines, inst_before, inst_after = [], {c: 0 for c in t["names"]}, {c: 0 for c in t["names"]}
    for img in sorted((ds / "images" / "train").glob("*.jpg")):
        r = t["r_img"].get(img.stem, 1.0)
        k = int(math.floor(r)) + (1 if rng.random() < (r - math.floor(r)) else 0)
        k = max(1, k)
        lines += [img.resolve().as_posix()] * k
        for row in t["per_img"].get(img.stem, []):
            inst_before[row[0]] += 1
            inst_after[row[0]] += k
    txt = out / "train_rfs.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    d = {"path": ds.resolve().as_posix(), "train": txt.resolve().as_posix(), "val": "images/val"}
    if (ds / "images" / "test").exists():
        d["test"] = "images/test"
    d.update(nc=len(t["names"]), names={int(i): n for i, n in sorted(t["names"].items())})
    yml = out / "data_rfs.yaml"
    yml.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    table = pd.DataFrame({"class": [t["names"][c] for c in t["names"]],
                          "img_freq_f_c": [round(t["f_c"][c], 3) for c in t["names"]],
                          "r_c": [round(t["r_c"][c], 2) for c in t["names"]],
                          "instances_before": [inst_before[c] for c in t["names"]],
                          "instances_after": [inst_after[c] for c in t["names"]]})
    table["share_before_%"] = (100 * table["instances_before"] / table["instances_before"].sum()).round(1)
    table["share_after_%"] = (100 * table["instances_after"] / table["instances_after"].sum()).round(1)
    return {"data_yaml": yml, "train_txt": txt, "n_lines": len(lines), "n_unique": t["n_images"], "table": table,
            "note": f"RFS threshold t={threshold}, max_repeat={max_repeat}, seed={seed}: {t['n_images']} صورة -> {len(lines)} إدخال في الـ train list"}


# ---- evidence helpers for experiment (b) ---------------------------------------------------------------------------
def small_object_report(cfg: dict, split: str = "train", imgsz_list=(640, 1024), small_side_px: float = 32.0,
                        dataset_dir: str | os.PathLike | None = None) -> pd.DataFrame:
    """بعد ما ultralytics يعمل resize للصورة (الضلع الطويل = imgsz)، كام % من الـ boxes جذر مساحتها < small_side_px (small بمعيار COCO = <32x32)؟
    بيقرا أبعاد الصور من الـ header بس (سريع)."""
    from PIL import Image
    ds = Path(dataset_dir or cfg["paths"]["dataset_dir"])
    rows = []
    for lf in sorted((ds / "labels" / split).glob("*.txt")):
        lab = _read_label_rows(lf)
        if not lab:
            continue
        with Image.open(ds / "images" / split / (lf.stem + ".jpg")) as im:
            W, H = im.size
        for c, xc, yc, w, h in lab:
            rows.append((c, w * W, h * H, max(W, H)))
    a = np.array(rows, dtype=float)
    res = []
    for s in imgsz_list:
        scale = s / a[:, 3]
        side = np.sqrt(a[:, 1] * scale * a[:, 2] * scale)
        res.append({"imgsz": s, "n_boxes": len(a), "median_side_px": round(float(np.median(side)), 1),
                    f"pct_small(<{int(small_side_px)}px)": round(100 * float((side < small_side_px).mean()), 1),
                    "pct_tiny(<16px)": round(100 * float((side < 16).mean()), 1)})
    return pd.DataFrame(res)


def read_insights(cfg: dict) -> str | None:
    """يقرا reports/insights_for_training.md (Essa) لو موجود."""
    p = Path(cfg["paths"]["reports"]) / "insights_for_training.md"
    return p.read_text(encoding="utf-8") if p.exists() else None


def imgsz_recommendation(cfg: dict, pct_small_threshold: float = 20.0) -> dict:
    """بيطبع توصية imgsz=1024 مبنية على (1) insights Essa لو موجودة (2) حساب مستقل للأجسام الصغيرة. الـ user هو اللي يقرر يشغّل ولا لأ."""
    rep = small_object_report(cfg)
    p640 = float(rep.loc[rep.imgsz == 640, [c for c in rep.columns if c.startswith("pct_small")][0]].iloc[0])
    ins = read_insights(cfg)
    ins_lines = [] if ins is None else [ln for ln in ins.splitlines() if any(k in ln.lower() for k in ("imgsz", "small", "1024"))]
    rec = p640 >= pct_small_threshold
    return {"report": rep, "pct_small_at_640": p640, "threshold": pct_small_threshold, "recommend_1024": rec,
            "insights_found": ins is not None, "insight_lines": ins_lines,
            "text": (f"{p640:.1f}% من الـ boxes أصغر من 32px (عند imgsz=640) — العتبة heuristic مني = {pct_small_threshold}% => "
                     + ("بنرشّح تجربة imgsz=1024 (تكلفتها ~2.5x وقت لكل epoch — تقدير)." if rec else
                        "مش بنرشّح 1024 من الأرقام دي لوحدها؛ لو بعد الـ baseline Essa لقت إن الـ recall بيقع على الأجسام الصغيرة (02B) ارجع للتجربة."))
                    + (" | insights Essa: موجودة." if ins else " | insights Essa: مش موجودة لسه (reports/insights_for_training.md) — شغّل 02A الأول.")}
