"""Generator for notebooks/03_Omar_Training.ipynb  (run: python -X utf8 notebooks/_build_03_omar_training.py).
The notebook is thin: all logic lives in src/train_utils.py."""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "03_Omar_Training.ipynb"
nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    cells.append(nbf.v4.new_code_cell(t.strip("\n")))


md("""
# 03 — Omar: Model Training (YOLO11 detection) — **T4 GPU**

**الهدف:** نجيب أحسن YOLO11 detector لـ 7 classes ضرر عربيات، بتجارب منظمة (تغيير واحد في كل تجربة) ونختار بالـ **val** بس.

**Colab:** `Runtime → Change runtime type → T4 GPU` *قبل* ما تبدأ. شغّل الخلايا بالترتيب. الـ baseline بس هو اللي بيشتغل بـ "Run all"؛ كل تجربة (a, b, c, d1, d2) ليها علامة `RUN[...]` في خلية الإعدادات — غيّرها لـ `True` وشغّل الخلية بتاعتها بإيدك (كل تجربة ساعات).
**لو الـ session اتقطعت:** افتح الخلية الأولى + خلية الـ dataset ثم خلية **Resume** (بتكمّل من `last.pt`)؛ ومن غير ما تعمل حاجة، أي تجربة خلصت قبل كده بتتعدّى أوتوماتيك (`skip_if_done`).
**Local (`mode=local`):** بيشغّل **smoke test فقط** (subset ~24 صورة، imgsz صغير، epoch واحد، CPU) عشان نثبت إن الـ pipeline شغال — **مش** تدريب حقيقي، وأرقامه ملهاش قيمة.

كل المنطق في `src/train_utils.py`. النتايج بتتسجّل في `reports/csv/experiments.csv` وفي `docs/03_Omar_LOG.md` (عن طريق `log_result`).
""")

md("## 1. Setup (cell-1 pattern: Drive، pip، sys.path، config، seed، versions)")
code('''
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/car_damage_project")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "tabulate", "pyyaml", "pandas", "matplotlib"], check=True)
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())
sys.path.insert(0, str(ROOT / "src"))

from common import load_config, set_seed, print_env
import logger
from logger import log_result

cfg = load_config()              # mode بيتحدد أوتوماتيك: colab / local
set_seed(cfg["seed"])            # 42
print_env()                      # versions + nvidia-smi
logger.configure(cfg)
print("mode:", cfg["mode"], "| ROOT:", ROOT)

import pandas as pd
from IPython.display import display, Image as IPImage
import train_utils as tu
P = cfg["paths"]
print("runs ->", P["runs"], "| models ->", P["models"], "| experiments.csv backend:", tu.experiments_backend())
''')

md("""
## 2. GPU check (بيوقف برسالة واضحة لو مفيش T4 — على Colab بس)
محليًا (`mode=local`) الخلية بتطبع بس وماتوقفش — لأن المحلي smoke على CPU.
""")
code('''
gpu = tu.check_gpu(cfg, require_t4=True)
''')

md("""
## 3. Dataset: unzip (بس لو مش موجود) + إعادة توليد `data.yaml` + Profile

على Colab: بيفك `dataset.zip` من Drive إلى `/content/dataset` **بس لو مش مفكوك**، ويعيد كتابة `data.yaml` بحيث `path` = المكان الفعلي (Ultralytics بيحل المسار النسبي غلط أحيانًا).
**Profile**: `full` (Colab) = المعاملات الاسمية زي ما هي. `smoke` (local) = نفس الأكواد بس بمعاملات مصغّرة ومن غير أي ادّعاء إنها نتايج حقيقية.
""")
code('''
profile = tu.get_profile(cfg)
if profile.smoke:   # label اللوج الأوتوماتيك = عدد صور الـ smoke subset الفعلي (مش 200)
    logger.configure(cfg, sample_n=profile.n_train + profile.n_val)
print("SMOKE" if profile.smoke else "FULL", "| data.yaml =", profile.data_yaml)
counts = pd.DataFrame(profile.info["counts"]).T
display(counts)
log_result("Omar", "Dataset جاهز (counts per split)", counts.reset_index().rename(columns={"index": "split"}))
''')

md("""
## 4. إعدادات التجارب + Time budget

**قرار الـ epochs:** `EPOCHS=50`, `PATIENCE=10` لكل التجارب (نفس القيم عشان المقارنة عادلة). السبب: التدريب من pretrained COCO weights (transfer learning) بيقارب بسرعة؛ 50 epoch فيها كفاية لـ plateau على ~9.5k صورة، والـ early stopping (patience=10) بيوقف قبل كده لو الـ val mAP50-95 ماتحسّنش 10 epochs. الـ default بتاع ultralytics (100 epoch / patience 50) أطول بكتير من اللي Colab المجاني يستحمله.
لو الوقت ضيق: قلّل `EPOCHS` **للكل** (الـ baseline كمان) — مش لتجربة واحدة.

### Colab time budget (⚠️ **ESTIMATE** — تخمين مبني على خبرة عامة، **مش مقاس**. الرقم الحقيقي بيتسجّل في `hyperparameters.json` و`duration_s` بعد أول run)
الـ train = ~9,575 صورة (الأصلية 204x153 … 2016x1512؛ ~31% منها 2016x1512)؛ Colab المجاني عنده ~2 vCPU فغالبًا الـ dataloader (فك JPEG كبير + mosaic) هو عنق الزجاجة مش الـ GPU.

| Run | التغيير الوحيد عن الـ baseline | وقت/epoch على T4 (تقدير) | 50 epochs (تقدير) |
|---|---|---|---|
| baseline | yolo11s, 640, batch 16 | ~3–6 دقايق | ~2.5–5 ساعات |
| (a) | model → yolo11m | ~5–8 دقايق | ~4–7 ساعات |
| (b) | imgsz → 1024 | ~7–12 دقايق | ~6–10 ساعات |
| (c) | augmentation preset | زي الـ baseline | ~2.5–5 ساعات |
| (d1)/(d2) | cls gain / repeat sampling | زي الـ baseline (d2: +~10–20% صور في الـ epoch) | ~2.5–6 ساعات |

> الـ session المجانية ممكن تنتهي بعد ساعات قليلة (مش مضمونة) → لذلك `save_period=10` + `last.pt` كل epoch على Drive + خلية Resume. لو مفيش وقت لكل التجارب: baseline ثم (a) ثم (d1)/(c)؛ (b) مشروطة بالأدلة (خلية 7).
> خيار ultralytics: `time=<ساعات>` (يتمرّر كـ hyp) بيحدّد مدة التدريب بالساعات ويعدّل الـ epochs تلقائيًا — مفيد لو session واحدة بس متاحة؛ بس بيخلّي عدد epochs مختلف بين التجارب فاستخدمه بحذر.
""")
code('''
EPOCHS, PATIENCE = 50, 10

# على Colab: غيّر True للتجربة اللي عايز تشغّلها (واحدة واحدة). في smoke كلها بتشتغل أوتوماتيك.
RUN = {"baseline": True,
       "a_model_m": False,
       "b_imgsz_1024": False,
       "c_augmentation": False,
       "d1_cls_gain": False,
       "d2_repeat_sampling": False}

def log_run(title, r):
    """يسجّل صف النتيجة في لوج Omar (محليًا: _local/docs، Colab: docs/)."""
    keys = ["run_name", "status", "best_epoch", "batch_used", "val_precision", "val_recall", "val_map50", "val_map50_95", "duration_s"]
    row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in keys}
    if r.get("skipped"):
        row["note"] = "skipped (خلص قبل كده)"
    if profile.smoke:
        row["note"] = "SMOKE — مش نتيجة حقيقية"
    log_result("Omar", title, pd.DataFrame([row]))
    display(pd.DataFrame([row]))

def show_curves(run_name):
    out = tu.curves_and_diagnosis(cfg, run_name)
    display(IPImage(str(out["png"])))
    print(out["diagnosis"]["text"])
    return out
''')

md("""
## 5. Baseline — `yolo11s.pt`, imgsz 640, batch 16, patience 10  (**تجربة المرجع**)

- `seed=42`، `deterministic=True`، AMP شغّال (default)، `project=` Drive `runs/`.
- batch بيتنصّف أوتوماتيك لو CUDA OOM (وبيتسجّل).
- augmentation = defaults بتاعة ultralytics (mosaic 1.0، hsv .015/.7/.4، fliplr .5، scale .5، translate .1).
- كل المعاملات بتتحفظ في `runs/baseline_s_640/hyperparameters.json` + `args.yaml` (ultralytics) + صف في `experiments.csv`.
""")
code('''
if profile.should_run(RUN, "baseline"):
    kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES, imbalance_notes="none (baseline)", notes="baseline")
    r_base = tu.train_run(cfg, profile.name("baseline_s_640"), **kw)
    log_run("Baseline (yolo11s / 640 / batch16)", r_base)
''')
md("### Baseline: curves + تشخيص أوتوماتيك")
code('''
if profile.should_run(RUN, "baseline"):
    o = show_curves(profile.name("baseline_s_640"))
    log_result("Omar", "Baseline — curves + diagnosis", f"الصورة: {o['png']}\\n\\n" + o["diagnosis"]["text"])
''')

md("""
## 6. تجربة (a) — حجم الموديل: `yolo11s` → `yolo11m` (تغيير واحد: model)
YOLO11m فيه ~2.3x parameters من s تقريبًا → سعة أكبر (ممكن يلقط أضرار دقيقة) بس أبطأ وأكتر استهلاك VRAM (batch ممكن يتنصّف أوتوماتيك — وده بيتسجّل في `batch` بالـ csv وفي notes؛ تنبيه: لو حصل ده فالمقارنة فيها تغييرين: model + batch).
""")
code('''
if profile.should_run(RUN, "a_model_m"):
    kw = profile.adapt(model="yolo11m.pt", imgsz=640, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES, imbalance_notes="none", notes="exp (a): model size s->m")
    r_a = tu.train_run(cfg, profile.name("exp_a_m_640"), **kw)
    log_run("Experiment (a): yolo11m / 640", r_a)
''')

md("""
## 7. تجربة (b) — `imgsz` 640 → 1024 (**شرطية**)
**مشروطة بالأدلة:** الخلية الأولى تقرا `reports/insights_for_training.md` (Essa) وتحسب بنفسها نسبة الـ boxes الصغيرة (<32px) بعد الـ resize؛ وبتطبع توصية. **أنت** اللي تقرر تشغّل الخلية التانية ولا لأ (بتكلّف ~2.5x وقت/epoch — تقدير).
الدليل الأقوى (إن الموديل فعلًا بيفوّت الأجسام الصغيرة) هييجي من 02B (recall حسب الحجم) بعد الـ baseline.
""")
code('''
rec = tu.imgsz_recommendation(cfg)
display(rec["report"])
print(rec["text"])
for ln in rec["insight_lines"]:
    print("  insights>", ln)
log_result("Omar", "Experiment (b) — توصية imgsz", rec["report"].assign(recommend_1024=rec["recommend_1024"]))
''')
code('''
if profile.should_run(RUN, "b_imgsz_1024"):
    kw = profile.adapt(model="yolo11s.pt", imgsz=1024, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES, imbalance_notes="none", notes="exp (b): imgsz 640->1024")
    r_b = tu.train_run(cfg, profile.name("exp_b_s_1024"), **kw)
    log_run("Experiment (b): yolo11s / imgsz 1024", r_b)
''')

md(f"""
## 8. تجربة (c) — Augmentation (تغيير واحد: *عائلة* augmentation واحدة لكل run)
اختار preset واحد في `AUG_CHOICE`: `photometric` (إضاءة/لون) أو `geometric` (scale/translate) أو `mixup`. كل run = عائلة واحدة.

**ملاحظة flipping:** `fliplr=0.5` (default) مناسب؛ التحفّظ والسبب:
> {{FLIP}}
""".replace("{FLIP}", "الـ classes بتوصف نوع الضرر مش اتجاهه فالـ label مش بيتغير بالـ flip الأفقي؛ التحفّظ لو أضفنا classes يمين/شمال (left/right lamp) أو عندنا نصوص/شعارات اتجاهها مهم — وقتها `fliplr=0`. `flipud=0` صح. `copy_paste` مش مفيد هنا (محتاج polygons — موجودة بس في مسار seg الاختياري)."))
code('''
AUG_CHOICE = "photometric"        # "photometric" | "geometric" | "mixup"
if profile.should_run(RUN, "c_augmentation"):
    preset = tu.AUG_PRESETS[AUG_CHOICE]
    print(AUG_CHOICE, "->", preset["hyp"], "|", preset["aug_notes"])
    kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES + " ; CHANGED: " + preset["aug_notes"], imbalance_notes="none",
                       notes=f"exp (c): augmentation preset {AUG_CHOICE}")
    r_c = tu.train_run(cfg, profile.name(f"exp_c_aug_{AUG_CHOICE}"), **kw, **preset["hyp"])
    log_run(f"Experiment (c): augmentation = {AUG_CHOICE}", r_c)
''')

md("""
## 9. تجربة (d) — Class imbalance (خيارين منفصلين، كل واحد تجربة)
الـ imbalance حقيقي: `scratch` ~14.6k instance مقابل `broken_glass` ~2.2k (≈6.6x، من الـ full scan). الـ split stratified فالنسب نفسها في train/val/test — فالـ val/test متوازنين بنفس الشكل (مهم لقراءة الـ mAP لكل class).

**(d1) `cls` loss gain 0.5 → 1.0** — loss-level. مش per-class weighting (ultralytics ماعندوش class weights في الـ loss)؛ بيزوّد وزن الـ classification عمومًا.
**(d2) Repeat Factor Sampling (image-level repeat)** — data-level: صور فيها classes نادرة بتتكرر في الـ train list (`r_c = max(1, sqrt(t/f_c))`, الـ val/test بتفضل زي ما هي). بدون نسخ ملفات (ملف txt بمسارات).
""")
code('''
if profile.should_run(RUN, "d1_cls_gain"):
    opt = tu.IMBALANCE_OPTIONS["cls_gain"]
    print(opt["explain"])
    kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES, imbalance_notes=opt["imbalance_notes"], notes="exp (d1): cls gain 1.0")
    r_d1 = tu.train_run(cfg, profile.name("exp_d1_cls1.0"), **kw, **opt["hyp"])
    log_run("Experiment (d1): cls=1.0", r_d1)
''')
code('''
if profile.should_run(RUN, "d2_repeat_sampling"):
    rfs_dir = Path(P["data_work"]) / ("omar_rfs_smoke" if profile.smoke else "omar_rfs")
    ds_dir = profile.data_yaml.parent if profile.smoke else Path(P["dataset_dir"])
    rfs = tu.build_rfs_dataset(cfg, threshold=0.25, max_repeat=3.0, out_dir=rfs_dir, dataset_dir=ds_dir)
    print(rfs["note"]); display(rfs["table"])
    log_result("Omar", "Experiment (d2) — Repeat Factor Sampling table", rfs["table"])
    kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=EPOCHS, patience=PATIENCE,
                       aug_notes=tu.AUG_DEFAULT_NOTES, notes="exp (d2): repeat factor sampling",
                       imbalance_notes="RFS image-level repeat t=0.25 max_repeat=3 (train only; val/test untouched) — " + rfs["note"])
    kw["data_yaml"] = rfs["data_yaml"]
    r_d2 = tu.train_run(cfg, profile.name("exp_d2_rfs"), **kw)
    log_run("Experiment (d2): repeat factor sampling", r_d2)
''')

md("""
## 10. Resume (لو الـ Colab session اتقطعت)
1. شغّل خلية 1 (setup) + خلية 3 (dataset) من الأول.
2. اكتب اسم الـ run المقطوع في `RESUME_NAME` (الجدول ده بيوريك الحالة: `interrupted/running` + عدد epochs اللي خلصت).
3. شغّل الخلية: `YOLO('.../weights/last.pt').train(resume=True)` — بيكمّل من آخر epoch محفوظ بنفس الإعدادات.

**في الـ smoke (محليًا):** الخلية بتعمل محاكاة قطع بعد epoch 1 (من 2) ثم resume فعلي لإثبات إن الآلية شغالة.
""")
code('''
RESUME_NAME = ""     # مثال: "baseline_s_640"
display(tu.list_runs(cfg))

if profile.smoke:
    kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=2, patience=PATIENCE, notes="resume demo (disconnect simulated after epoch 1)")
    kw["epochs"] = 2
    name = profile.name("resume_demo")
    r1 = tu.train_run(cfg, name, _simulate_disconnect_after=1, **kw)
    print("بعد القطع:", r1["status"])
    display(tu.list_runs(cfg))
    r2 = tu.resume_run(cfg, name, data_yaml=profile.data_yaml)
    log_run("Resume demo (smoke: قطع بعد epoch 1 ثم resume)", r2)
elif RESUME_NAME:
    r_res = tu.resume_run(cfg, RESUME_NAME, data_yaml=profile.data_yaml)
    log_run(f"Resume: {RESUME_NAME}", r_res)
else:
    print("مفيش RESUME_NAME — مفيش حاجة تتكمّل.")
''')

md("""
## 11. اختيار أحسن موديل — بـ **val فقط** → `models/best.pt`
- المعيار: **val mAP50-95** (tie-break: mAP50 ثم recall). **ممنوع** أي عمود `test_*` — `select_best` بيرفض.
- ليه val مش test: الـ val جزء من عملية الاختيار (بنقارن بيه runs وبنضبط عليه)، أما الـ test فامتحان نهائي بيتفتح مرة واحدة على الموديل المختار (Essa — 02B)؛ لو اخترنا بيه كمان، رقمه بيتفاءل (selection bias).
- ليه mAP50-95: أصرم من mAP50 (بيحاسب على دقة الـ box عبر IoU 0.5→0.95) وهو نفسه معيار ultralytics لـ `best.pt` جوه الـ run.
""")
code('''
sel = tu.select_best(cfg, include_smoke=profile.smoke)
display(sel["table"])
print("SELECTED:", sel["selected"]["selected_run"], "|", sel["selected"]["metric"], "=", round(sel["selected"]["value"], 4))
print("best.pt ->", sel["best_pt"], "| ضمن الضوضاء مع التاني؟", sel["within_noise"])
if profile.smoke:
    print("⚠️ ده smoke model (مش حقيقي) — محفوظ في", sel["best_pt"], "عشان نختبر الـ pipeline (02B محليًا) بس.")
log_result("Omar", "اختيار أحسن موديل (val only)", sel["table"])
log_result("Omar", "best.pt", f"selected={sel['selected']['selected_run']} | {sel['selected']['metric']}={sel['selected']['value']:.4f} | path={sel['best_pt']}"
           + (" | SMOKE (مش موديل حقيقي)" if profile.smoke else ""))
''')

md("""
## 12. Training curves للموديل المختار + إزاي تقراها
- **train loss vs val loss** (box/cls/dfl): الاتنين بينزلوا مع بعض = تعلّم سليم. لو train بينزل و**val بيطلع** بعد نقطة = **overfitting** (بيحفظ الـ train). لو الاتنين **عالية ومش بتنزل** (و mAP واطي) = **underfitting** (موديل صغير/epochs قليلة/lr غلط/داتا صعبة).
- **mAP50 / mAP50-95**: لو لسه طالع في آخر epochs = لسه بيتعلّم (under-trained). لو مسطّح = plateau. best epoch هو اللي بيتحفظ كـ `best.pt`.
- الـ train loss عندنا بيتحسب مع augmentation (mosaic…) فبيبقى أعلى من val في أول epochs — ده طبيعي مش overfitting.
- التشخيص النصي تحت **heuristics** (عتبات مكتوبة في `diagnose_training`) مش إثبات، وصياغته شرطية بالأرقام الفعلية.
""")
code('''
best_name = sel["selected"]["selected_run"]
o = show_curves(best_name)
log_result("Omar", f"Curves + diagnosis للموديل المختار ({best_name})", f"الصورة: {o['png']}\\n\\n" + o["diagnosis"]["text"])
''')

md("## 13. جدول كل التجارب (`experiments.csv`)")
code('''
exp = tu.read_experiment_table(cfg)
cols = ["run_name", "model", "imgsz", "batch", "epochs", "best_epoch", "val_precision", "val_recall", "val_map50", "val_map50_95", "notes"]
display(exp[cols])
log_result("Omar", "experiments.csv (val metrics فقط — test بتملاه Essa في 02B)", exp[cols])
print("المرحلة الجاية: 02B_Essa_Model_Evaluation على", sel["best_pt"])
''')

md("""
## 14. (اختياري، **لم يُنفَّذ**) مسار YOLO11-seg
**الحالة: not done — بيتعمل بس لو فاضل وقت بعد ما الـ detection يخلص.** مفيش كود هنا بيتشغّل ومفيش أي رقم.

الفكرة لو اتعمل: الـ polygons موجودة في الـ JSON الأصلي (`all_x`, `all_y`) بس الـ dataset المتجمّد (Hady) فيه boxes بس، فالـ seg محتاج *dataset مشتق جديد* (نفس الـ split manifest عشان مفيش leakage) بصيغة YOLO-seg: كل سطر `class_id x1 y1 x2 y2 ... xn yn` (إحداثيات polygon معيارية)، بعد تطبيق نفس قواعد الـ cleaning على الـ polygon (clip ≤5px…). بعدها: `YOLO("yolo11s-seg.pt").train(data=<seg data.yaml>, ...)` ومعاه `copy_paste` يبقى له معنى (محتاج segments). **لم يُجرَّب على داتا حقيقية ولا على عينة.**
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, OUT)
print("wrote", OUT)
