# 03 — Omar (Model Training) — Study Log

> اللوج ده مكتوب أثناء الشغل. الأرقام فيه 3 أنواع، ومتعلّمة بوضوح:
> - **`local sample test`**: من تشغيل حقيقي محلي (CPU، عينة الـ 200 صورة، وبالتحديد subset **24 train + 8 val = 32 صورة** من `_local/dataset`). الأرقام دي **بتثبت إن الـ pipeline شغال بس** — ملهاش أي قيمة كنتيجة موديل (epoch واحد، imgsz 320، موديل nano، 24 صورة).
> - **`unit test`**: اختبارات من غير تدريب (`tests/test_omar_train_utils.py`) على منحنيات synthetic وبيانات مصطنعة — بتثبت منطق الكود، مش أرقام موديل.
> - **`⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`**: نتايج التدريب الكامل على T4. النوتبوك بيضيفها تحت في آخر الملف عن طريق `log_result` (محليًا بتكتب في `_local/docs/03_Omar_LOG.md` مش هنا). **أنا ماكتبتش ولا رقم منها بإيدي.**
>
> ## ⚠️ تنبيه أساسي: **التدريب الكامل (baseline 50 epoch + التجارب a/b/c/d) لم يُشغَّل.** مفيش GPU محليًا، ومفيش أي نتيجة حقيقية للموديل لسه. اللي اتشغّل محليًا هو smoke test صغير (اشرح تحت) + unit tests.

---

## 1) الهدف

أنا Omar، مسؤول عن **Model Training**: أدرّب YOLO11 (detection) على الـ dataset المتجمّد اللي Hady طلّعه، بتجارب منظمة، وأختار أحسن موديل **بالـ val فقط** وأطلّعه في `models/best.pt` عشان Essa تقيّمه (02B) وSaudi يحطه في الـ app.

ليه ده مهم؟ لو التجارب اتعملت بالعشوائي (غيّرت 3 حاجات مرة واحدة) مش هنعرف إيه اللي حسّن النتيجة. ولو اخترنا الموديل بالـ test، الـ test يتحوّل لـ val تاني ورقمه النهائي بيبقى متفائل (selection bias). ولو التدريب اتقطع على Colab من غير resume/حفظ على Drive نخسر ساعات.

## 2) المدخلات

| من | إيه |
|---|---|
| Hady | `dataset.zip` (يتفك لـ `/content/dataset`) فيه `images/{train,val,test}` و`labels/…` (`class_id xc yc w h`) و`data.yaml`. الـ contract في `docs/01_Hady_LOG.md` والدالة `export_dataset.write_data_yaml`. الـ full-scan (`_local/full_scan/summary.md`): 13,945 صورة، 36,081 region، imbalance (`scratch` 14,647 مقابل `broken_glass` 2,221 instance)، أحجام صور من 204x153 لـ 2016x1512 (69 مقاس). split بعد التنضيف: train 9,575 / val 2,053 / test 2,052 صورة. |
| Essa | `src/experiments.py` (`upsert_row`, `read_experiments`) — بستخدمه فعلًا (موجود وقت الاختبار). و`reports/insights_for_training.md` (متولّد من الداتا؛ بقراه في تجربة imgsz). |
| الـ coordinator | `config.yaml`, `src/common.py`, `src/logger.py`, `docs/_team_brief.md`, الـ spec. |
| بيئة | ultralytics **8.4.218**, torch 2.15.0+cpu, Python 3.13, Windows 11، مفيش GPU. (المحلي: `workers=0`.) |

---

## 3) المهام (Task by Task)

### Task 0 — قراءة الـ contract + تجهيز الداتا (unzip لو مش موجودة، `data.yaml`، GPU check، الأوزان)

**عملت إيه:** في `src/train_utils.py`: `prepare_dataset(cfg)` و`gpu_info()`/`check_gpu(cfg)` و`resolve_weights(cfg, name)` و`make_smoke_subset(...)` و`get_profile(cfg)`.

**ليه:** على Colab الداتا لازم تتفك من Drive لـ `/content/dataset` (قراءة 14k ملف من Drive بطيئة) — بس مرة واحدة في الـ session، ومحتاجين `data.yaml` بـ `path` يشاور على المكان الفعلي. وتدريب من غير GPU على Colab معناه ساعات ضايعة، فلازم نوقف بدري برسالة واضحة.

**عملته إزاي:**
- `prepare_dataset`: لو `dataset_dir/images/train` فيه ملفات → skip. لو لأ → `zipfile.extractall` في فولدر مؤقت جنب الهدف **ثم rename** (عشان لو الـ session اتقطعت في النص ما يفضلش dataset نص-مفكوك يتفهم غلط إنه كامل). بعدها بيعيد توليد `data.yaml` بدالة Hady (`write_data_yaml`، مع fallback مطابق لو الـ import فشل) وبيتأكد إن عدد الصور = عدد الـ labels في كل split.
- `check_gpu(cfg)`: على Colab بيرمي `RuntimeError` برسالة بالعربي ("Runtime → Change runtime type → T4 GPU") لو مفيش CUDA أو الـ GPU مش T4 (`require_t4=True`). محليًا (`mode=local`) بيطبع بس ومايوقفش (لأن المحلي smoke على CPU).
- `resolve_weights`: بيدوّر على `models/pretrained/<name>` ثم `models/<name>`؛ لو مش موجود بيحمّله بـ `attempt_download_asset` لـ `models/pretrained/` (على Colab = Drive فمش بيتحمّل تاني). ده بيمنع إن ultralytics يحمّل لـ cwd (`/content`) كل session.
- `get_profile(cfg)`: **Profile** واحد بيفصل الـ full (Colab) عن الـ smoke (محلي): في smoke بيبني subset ويصغّر (imgsz 640→320، 1024→416، epochs=1، batch≤8، CPU، workers=0، `yolo11s→yolo11n`، `yolo11m→yolo11s`) ويكتب `SMOKE` في الـ notes وبيسمّي الـ runs `smoke_*`. ده اللي بيخلّي النوتبوك نفسه يتنفّذ محليًا وعلى Colab بنفس الكود.

```python
# الاستخدام (من النوتبوك)
profile = tu.get_profile(cfg)                       # unzip لو لازم + data.yaml + smoke subset لو local
kw = profile.adapt(model="yolo11s.pt", imgsz=640, batch=16, epochs=50, patience=10)
```

**القرارات:** (1) ما غيّرتش `config.yaml` (ولا ضفت مفاتيح) — الـ defaults (`BASELINE`) ثوابت في `train_utils.py`. (2) الـ smoke بيعمل **copy** صغير (24/8 صورة) مش symlink (Windows symlinks محتاجة صلاحيات). (3) اختيار الـ subset seeded (seed 42) وgreedy عشان يغطي أكبر عدد classes.

**النتيجة (local sample test):** `[dataset] موجود بالفعل … skip unzip`، counts: train 131 / val 30 / test 30 صورة (labels مطابقة). smoke subset: 24 train + 8 val، مفيش test. على Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab` (وقت الـ unzip الفعلي).

**مشاكل:** `attempt_download_asset` بيطبع progress bar طويل في الـ terminal (بس شكلي؛ تجاهلته في اللوج). مفيش bugs في الخطوة دي.

---

### Task 1 — `train_run`: الـ baseline + تسجيل كل hyperparameter + batch-halving على OOM

**عملت إيه:** `train_run(cfg, run_name, model, imgsz, batch, epochs, patience, **hyp)` — دالة واحدة لكل تجربة.

**ليه:** كل تجربة لازم تتسجّل بالكامل (عشان نعرف نعيدها ونقارنها)، ولازم ما تقعش بـ `CUDA out of memory` على T4 (16GB) خصوصًا imgsz 1024 أو yolo11m. وبدون seed ثابت نتيجتين لنفس الإعدادات ممكن يختلفوا فمش هنعرف الفرق من التغيير ولا من العشوائية.

**عملته إزاي (خطوة خطوة):**
1. أتحقق إن أسماء الـ `**hyp` موجودة فعلًا في `ultralytics.utils.DEFAULT_CFG_DICT` (typo زي `mosiac` بيرمي `ValueError` بدل ما يتجاهله) وإنها مش من المفاتيح اللي الدالة بتديرها (`data/project/name/seed/...`).
2. لو فولدر الـ run موجود: لو `status=finished` → skip (`skip_if_done`، مفيد بعد disconnect)؛ لو مش مخلّص → `FileExistsError` برسالة تقول استخدم `resume_run`؛ `overwrite=True` بيمسحه (بحارس إنه جوه `runs/`).
3. بكتب `runs/<run_name>/hyperparameters.json` **قبل** التدريب (status=running): كل الـ args + `hyp` + env (ultralytics/torch/python/GPU) + تاريخ. وبكتب صف في `experiments.csv` (notes فيها RUNNING). ultralytics كمان بيكتب `args.yaml` الكامل بنفسه.
4. التدريب: `YOLO(weights).train(data=…, epochs, imgsz, batch, patience, project=<Drive runs/>, name=run_name, exist_ok=True, seed=42, deterministic=True, device, workers, save_period, **hyp)`.
5. لو حصل OOM: `_is_oom(e)` بيمسك `torch.cuda.OutOfMemoryError`/أي رسالة فيها "out of memory"، بيفضّي الـ cache، وبينصّف الـ batch (لحد `min_batch=2`) ويعيد: لو لسه ما فيش `last.pt` (أول epoch) → ابدأ من نضيف (بيمسح نواتج المحاولة الفاشلة عدا الـ json — لأن `results.csv` بيتكتب append وكان هيتلوّث)؛ لو فيه `last.pt` (OOM في النص) → **resume من `last.pt` بالـ batch الأصغر** (ultralytics بيسمح بتغيير `batch` وقت الـ resume). كل حدث OOM بيتسجّل في الـ json (`effective.oom_events`) وفي عمود `notes` وعمود `batch` في الـ csv بيتملى بالـ batch **الفعلي**.
6. بعد التدريب: **val صريح** على `split="val"` بـ `best.pt` (`_final_val`) → precision/recall/mAP50/mAP50-95 + mAP لكل class في الـ json، و`best_epoch` من `results.csv` (epoch أعلى mAP50-95)، وصف الـ csv بـ `val_*`. **الـ test مابيتقراش خالص** (أعمدة `test_*` بتتملى من Essa في 02B).

```python
r = tu.train_run(cfg, "baseline_s_640", model="yolo11s.pt", imgsz=640, batch=16, epochs=50, patience=10,
                 aug_notes=tu.AUG_DEFAULT_NOTES, imbalance_notes="none (baseline)")
# -> runs/baseline_s_640/{weights/best.pt,last.pt, results.csv, args.yaml, hyperparameters.json, final_val/}
```

**القرارات:**
| قرار | البدائل | ليه |
|---|---|---|
| baseline = `yolo11s.pt`, 640, batch 16 | n / m | متفق عليه في الـ spec. s توازن معقول بين السرعة والدقة على T4. |
| **epochs=50, patience=10** | default بتاع ultralytics (100 / 50) | transfer learning بيقارب بسرعة؛ ~9.5k صورة؛ patience=10 بيوقف لو mAP50-95 ماتحسّنش 10 epochs. 100 epoch × (3–6 دقايق، تقدير) أكتر من اللي Colab المجاني بيستحمله. نفس القيم لكل التجارب (مقارنة عادلة). لو الوقت ضيق نقلّلها **للكل**. |
| `seed=42` + `deterministic=True` | `deterministic=False` (أسرع شوية) | تكرار نفس النتيجة تقريبًا؛ ملاحظة: حتى مع كده الـ GPU/AMP ممكن يدّي فروق صغيرة جدًا بين مرتين، فمش بنعتمد على فروق أقل من ~0.5 نقطة. |
| AMP شغّال (default) | `amp=False` | أسرع ~2x وبيوفر VRAM على T4 (explained تحت). |
| `save_period=10` (لو epochs≥20) + `last.pt` كل epoch | كل epoch | `last.pt` بيتحفظ كل epoch على Drive (ده اللي resume بيستخدمه)؛ `epochN.pt` كل 10 لنسخ احتياطية من غير ما نملا Drive. |
| `workers=0` على Windows / 2 على Colab | 8 (default) | Windows + spawn + مسار عربي = multiprocessing بيعلّق؛ Colab المجاني معاه ~2 vCPU. |
| `patience` على mAP50-95 | على loss | ultralytics بيستخدم `fitness` = mAP50-95 فقط في 8.4.218 (`w=[0,0,0,1]` في `metrics.py`) — اتأكدت من الكود. |
| `val` صريح بعد التدريب | الاعتماد على نتيجة الـ trainer | بيضمن إنه على split الـ val بالظبط وبنفس imgsz/batch المسجّلين، وبيخلّي مصدر الأرقام واضح. |

**اكتشاف من قراءة الكود:** ultralytics 8.4.218 فيه أصلًا auto-reduce للـ batch عند OOM **في أول epoch فقط** (لحد 3 محاولات). الطبقة بتاعتنا إضافية: بتغطي أي epoch (resume بـ batch أقل)، وبتسجّل الحدث.

**النتيجة:**
- unit tests (`tests/test_omar_train_utils.py`): رفض hyp غلط/محجوز ✔.
- **اختبار OOM محاكى** (مش حقيقي — مفيش GPU): غلّفت `YOLO.train` بـ wrapper بيرمي `RuntimeError("CUDA out of memory…")` لما `batch>4`: (أ) OOM في أول epoch: `batch 8 → 4` وخلّص بنجاح، `oom_events=[{from:8,to:4}]`؛ (ب) OOM من callback بعد حفظ epoch 1 (في النص): اتعمل **resume من `last.pt` بـ batch=4** وخلّص. الاتنين `status=finished`, `batch_used=4`. ده بيثبت منطق الـ halving؛ **مش** بيثبت سلوكه مع OOM حقيقي على CUDA (محتاج Colab).
- التدريب الفعلي: انظر Task 6.
- Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل قابلتني وحلّيتها:**
- **bug:** أول نسخة كتبت `duration_s` بعد ما ترجع من الحلقة، فالـ run المقطوع (interrupted) ماكانش بيحفظ مدة الجزء اللي اتنفّذ. **الحل:** كتابة الـ json (`status=interrupted` + `duration_s`) قبل الـ return.
- ملاحظة تصميم: ultralytics لو لقى فولدر الـ run موجود بيعمل `name2` تلقائيًا؛ ده كان هيبوّظ الـ resume/الـ skip، فبمرّر `exist_ok=True` وأنا اللي بدير حالة الفولدر.

---

### Task 2 — `resume_run` (disconnect-safe)

**عملت إيه:** `resume_run(cfg, run_name, data_yaml=None, batch=None)` + `list_runs(cfg)`.

**ليه:** Colab المجاني بيقطع. `last.pt` بيتحفظ على Drive كل epoch فنقدر نكمّل من آخر epoch من غير ما نبدأ من الصفر (بيحفظ كمان حالة الـ optimizer والـ EMA والـ epoch).

**عملته إزاي:** `YOLO(".../weights/last.pt").train(resume=True, data=…, batch=…, device=…, workers=…)`. ultralytics بيرجّع باقي الإعدادات من الـ checkpoint (وبيسمح بتغيير `batch/data/device/workers/imgsz/patience/save_period…` فقط — اتأكدت من `check_resume` في الكود)، فبمرّر `data` الجديد لو مسار الداتا اتغيّر في session جديدة. بعد الإنهاء بيعمل نفس `_finalize` (final val + صف الـ csv). `list_runs` بيعرض كل الـ runs وحالتها (`running/interrupted/finished`) وعدد epochs اللي خلصت. لو الـ run خلص بالفعل بيطبع "مفيش حاجة تتكمّل".

**القرارات:** الـ resume بياخد الـ batch الأخير الناجح (وأصغر من آخر OOM) افتراضيًا. حالة "الـ run وقف قبل ما يوصل لأول `last.pt`" → رسالة تقول ابدأه بـ `train_run`.

**النتيجة (local sample test):** حاكيت قطع الـ Colab بـ callback `on_model_save` بيرمي `SimulatedDisconnect` بعد epoch 1 من 2 (الـ checkpoint `last.pt` اتحفظ قبل القطع) → `list_runs` وريّت `interrupted`, `epochs_done=1` من 2 → `resume_run` كمّل "from epoch 2 to 2 total epochs" وخلّص → `finished`, `epochs_done=2`. الأرقام في جدول Task 6. (القطع **محاكى**، مش disconnect حقيقي.)

**مشاكل:** مفيش.

---

### Task 3 — التجارب (a)–(d): تغيير واحد في كل مرة + خيارات الـ imbalance

**عملت إيه:** كل تجربة ليها خلية مستقلة ومعنونة في النوتبوك، واسم run، وصف في `experiments.csv`. الكل مقارنة بالـ baseline (تغيير واحد عنه). كل التجارب بتتحكم فيها علامات `RUN[...]` (على Colab بس الـ baseline = `True`؛ الباقي بتشغّله بإيدك لأن كل واحدة ساعات).

| تجربة | التغيير الوحيد | ليه |
|---|---|---|
| (a) `exp_a_m_640` | `yolo11s → yolo11m` | سعة أكبر؛ لو الـ underfitting هو المشكلة. تكلفة: وقت/VRAM. |
| (b) `exp_b_s_1024` | `imgsz 640 → 1024` | **شرطية** بالأدلة (تحت). |
| (c) `exp_c_aug_<preset>` | عائلة augmentation واحدة: `photometric` (hsv)، `geometric` (scale/translate)، `mixup` | نختبر أي نوع تنويع يفيد. كل preset run لوحده. |
| (d1) `exp_d1_cls1.0` | `cls` 0.5 → 1.0 | loss-level (تحت). |
| (d2) `exp_d2_rfs` | Repeat Factor Sampling | data-level (تحت). |

**(b) — الشرط:** خلية بتقرا `reports/insights_for_training.md` (Essa) وبتحسب بنفسها (`small_object_report`) نسبة الـ boxes اللي جذر مساحتها < 32px **بعد الـ letterbox** على imgsz 640 و1024، وبتطبع توصية لو النسبة ≥ 20% (العتبة دي **heuristic مني**). **مش بتشغّل التجربة أوتوماتيك** — المستخدم يقرر. الدليل الأقوى (إن الموديل فعلًا بيفوّت الصغير) بييجي من 02B (miss rate per size) بعد الـ baseline.
**النتيجة (local sample test، عينة train فيها 302 box):** 17.5% أصغر من 32px عند 640، و7.9% عند 1024، (و4.3% < 16px عند 640). توصية الكود: لا نرشّح 1024 (17.5% < 20%). insights Essa على نفس العينة قالت 16.8% / 7.2% (طريقة حساب مساحة مختلفة شوية) ونفس الاستنتاج: "`imgsz=640` is probably enough". **ده على عينة 200 صورة — القرار الحقيقي يتاخد من الداتا الكاملة.**

**(c) — augmentation + ملاحظة flipping:** الـ defaults: mosaic=1.0 (آخر 10 epochs بيتقفل بـ `close_mosaic`)، hsv_h/s/v = .015/.7/.4، fliplr=0.5، flipud=0، scale=.5، translate=.1، mixup=0.
`fliplr=0.5` **مناسب هنا**: الـ classes بتوصف *نوع* الضرر (scratch/dent/…) مش اتجاهه، فالـ label مش بيتغير لو الصورة اتعكست أفقيًا. **التحفّظ (left/right):** لو أضفنا classes بتفرّق يمين/شمال (مثلًا `left_headlamp`/`right_headlamp`) أو فيه نصوص/شعارات اتجاهها مهم، الـ flip بيبوّظ الـ label أو يعمل صور غير واقعية، فوقتها `fliplr=0`. مع الـ 7 classes الحالية مفيش مشكلة (`broken_lamp` مش مقسّمة يمين/شمال). `flipud=0` صح (العربيات مش بتتقلب). **`copy_paste`:** مش بنستخدمه — ultralytics بيحتاج polygon segments (في 8.4.218 الـ default.yaml نفسه بيقول "needs polygon labels")، وإحنا في detection بـ boxes، فمالوش تأثير هنا.

**(d) — class imbalance (خيارين منفصلين):**
- الوضع الحقيقي (full scan): `scratch` 14,647 مقابل `broken_glass` 2,221 instance (~6.6x). الـ split stratified فنفس النسبة في train/val/test.
- **(d1) `cls` loss gain 0.5→1.0:** بيضاعف وزن classification loss. **مهم:** ده مش per-class weighting (الـ loss في ultralytics `BCEWithLogits` من غير class weights) — بيزوّد الإشارة لكل الـ classes بما فيها `scratch`، فتأثيره على الـ imbalance غير مباشر. ما اتعملش custom loss (خارج النطاق).
- **(d2) Repeat Factor Sampling** (LVIS, Gupta et al. 2019) على مستوى الصورة: `f_c` = نسبة صور الـ train اللي فيها class c؛ `r_c = max(1, sqrt(t / f_c))`؛ `r_img = max(r_c)` لكل class في الصورة (مقصوص بـ `max_repeat=3`)؛ التكرار الكسري → عدد صحيح بـ stochastic rounding seeded. التنفيذ: ملف `train_rfs.txt` فيه مسارات الصور (المسار بيتكرر) + `data_rfs.yaml` بيشاور عليه — **من غير نسخ ملفات**، والـ val/test زي ما هم (مفيش repeat فيهم). `t=0.25` قيمة افتراضية **مني** (7 classes بس فمش بنستخدم 0.001 بتاع LVIS) — الجدول بيتطبع عشان تشوف الأثر قبل التدريب.
  **اتجرّب فعلًا:** unit test على داتا مصطنعة (نادر في صورة واحدة من 10: `f=0.1`, `r=sqrt(0.5/0.1)=2.236` → النسخ 2–3؛ الصورة الـ background بتفضل؛ نفس الـ seed = نفس الملف). وعلى عينة الـ 131 صورة train: **131 صورة → 151 إدخال** (instance share: `puncture` 7.3%→10.2%، `broken_glass` 6.3%→7.6%، `scratch` 36.8%→36.5%)، وبعدين تدريب حقيقي لـ epoch واحد على smoke subset (`Using 30 train` = 24 صورة + 6 تكرار) — يثبت إن ultralytics بيقبل الـ txt list بمسارات مكررة فعلًا.
  تنبيه: ultralytics بيكتب `labels/train.cache` وبيتحقق من hash قايمة الصور، فأول مرة بعد/قبل RFS بيعيد بناء الـ cache (دقيقة تقريبًا) — ملهاش تأثير على النتيجة.

**ملاحظات على "تغيير واحد في المرة":** (a) لو الـ batch اتنصّف أوتوماتيك بسبب OOM يبقى المقارنة فيها تغييرين (model + batch) — بيتسجّل في `batch` و`notes`. ومفيش تجربة "combo" (أحسن الكل مع بعض) في النوتبوك — ممكن تتضاف بعد نتايج a–d.

**مشاكل قابلتني:**
- أول مسودة لاختبار `test_bad_hyp_name` كان فيها `batch=3` وكان هيشغّل تدريب فعلي بدل ما يختبر الرفض (لأن `batch` باراميتر عادي في `train_run`)؛ اكتشفتها قبل التشغيل وغيّرتها لمفاتيح محجوزة (`data`, `project`).
- في `build_rfs_dataset` كنت بحط `test: images/test` دايمًا؛ ده كان هيبوّظ مع الـ smoke subset (مفيش test). **الحل:** يضيف `test` بس لو الفولدر موجود.

---

### Task 4 — `select_best`: الاختيار بالـ val فقط → `models/best.pt`

**عملت إيه:** `select_best(cfg, include_smoke=False, metric="val_map50_95", tie_margin=0.005)`.

**ليه val مش test:** الـ val بيتستخدم أصلًا لتوجيه التدريب (early stopping/اختيار `best.pt`) ولمقارنة التجارب — ده مقبول. الـ test هو **الامتحان النهائي** اللي بيتفتح مرة واحدة على الموديل المختار (Essa في 02B). لو اخترنا بيه كمان، بنكون بنضبط على الـ test فرقمه بيتفاءل. فالدالة **بترفض** أي `metric` مش بيبدأ بـ `val_`، ومابتقراش أعمدة `test_*`.
**ليه mAP50-95 معيار أساسي:** متوسط الـ AP على IoU من 0.5 لـ 0.95 → بيحاسب على **دقة** تحديد الـ box (مهم في تقدير مساحة الضرر) مش بس "لقيته تقريبًا" (mAP50 أسهل ويتشبّع). وهو نفسه معيار ultralytics لـ `best.pt`. tie-break: mAP50 ثم recall. لو الفرق بين أول اتنين < 0.005 بنعلّم `within_noise` (الـ val ~2k صورة والـ GPU غير deterministic تمامًا → فروق صغيرة ضوضاء) ويبقى الاختيار اليدوي للأبسط/الأسرع.

**عملته إزاي:** بيقرا الجدول من `experiments.read_experiments` (Essa)، بيشيل الصفوف اللي مفيهاش val metric أو weights، **وصفوف الـ SMOKE** (إلا لو `include_smoke=True` — محليًا بس) **وصفوف الـ stock/untrained** (مش موديلات متدربة على داتانا — ضفت الاستبعاد ده بعد ما لقيت صف `stock_yolo11n` بتاع Essa في الجدول)، بيرتّب، بينسخ `best.pt` لـ `models/best.pt` ويكتب `models/best_selection.json` (الاختيار + الترتيب الكامل + الـ rationale).

**النتيجة:** unit test (`test_select_best_val_only`): run `b` (val 0.45، test 0.10) بيتختار على `a` (val 0.40، test 0.99) → بيتجاهل الـ test ✔؛ run SMOKE بـ val أعلى بيتستبعد ✔؛ `metric="test_map50_95"` → `ValueError` ✔. على الـ smoke runs: انظر Task 6. Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل:** صف `stock_yolo11n` (من اختبار Essa) كان ممكن يدخل المنافسة في الاختيار — اتعالج بالاستبعاد الدائم + unit test.

---

### Task 5 — منحنيات التدريب + تشخيص نصي أوتوماتيك

**عملت إيه:** `plot_training_curves(results.csv, png)` + `diagnose_training(results.csv, epochs_planned, patience)` + `curves_and_diagnosis(cfg, run_name)`.

**ليه:** الرقم النهائي لوحده مايقولش *ليه* الموديل كده. المنحنيات بتوضّح هل المشكلة overfitting (محتاج regularization/augmentation/داتا) ولا underfitting (محتاج موديل أكبر/epochs أكتر).

**عملته إزاي:** 6 رسومات: box/cls/dfl loss (train مقابل val)، val mAP50 و mAP50-95 مع best epoch، precision/recall، والـ total loss. التشخيص heuristics مكتوبة صراحةً في docstring الدالة، وصياغته شرطية بالأرقام الفعلية:
- **overfitting signal:** الـ val loss الكلي ارتفع ≥5% من أدنى قيمة، بعد ≥3 epochs من القاع، والـ train loss لسه أقل من قيمته عند القاع.
- **still improving (under-trained):** أحسن mAP50-95 في آخر epoch أو اللي قبله بـ 2، وميله موجب في آخر ≤5 epochs.
- **plateau:** تحسّن < 0.005 في آخر 10 epochs.
- **فجوة val/train** (مع تنبيه إن الـ train loss محسوب مع augmentation فبيبقى أعلى).
- **مستوى منخفض** (mAP50-95 < 0.2 — عتبة مني) ، و**early stopping** (patience).
- لو الـ run < 5 epochs: بيقول صراحةً إن الحكم مش ممكن.

**النتيجة (unit tests على منحنيات synthetic، مش موديل):** منحنى val-loss بيوصل قاع عند epoch 15 ثم يطلع 40% مع نزول train → `overfitting_signal=True`؛ منحنى كله بينزل ومAP بيطلع لحد آخر epoch → `still_improving=True` و`overfitting_signal=False`؛ mAP مسطّح بعد epoch 20 → `plateau` + رسالة early stopping؛ run من epochين → "too_short". على الـ smoke runs (1–2 epoch): بيطلّع جملة "الـ run قصير جدًا لأي حكم" — ده السلوك الصح. الشرح الحقيقي لمنحنيات الـ baseline: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل:** مفيش. (ملحوظة: العتبات تقديرية؛ مش بتحلّ محل النظر في الرسم.)

---

### Task 6 — النوتبوك `03_Omar_Training.ipynb` + الـ smoke test المحلي

**عملت إيه:** `notebooks/03_Omar_Training.ipynb` (متولّد من `notebooks/_build_03_omar_training.py` — شغّله بـ `python -X utf8 notebooks/_build_03_omar_training.py` لو عدّلت). رفيع: كل خلية بتنادي `train_utils` وتعرض وتعمل `log_result("Omar", …)`. الخلايا: setup (cell-1 pattern) → **GPU check** (يوقف لو مش T4 على Colab) → dataset/profile → إعدادات + **Colab time budget (ESTIMATE)** → baseline → curves/diagnosis → (a) → (b: توصية ثم تشغيل) → (c) → (d1) → (d2) → **Resume** → select-best → curves للأحسن + شرح → جدول التجارب → (مسار seg: markdown فقط، لم يُنفَّذ).

**Colab time budget (⚠️ ESTIMATE — تخمين مني مبني على خبرة عامة، مش مقاس؛ الأوقات الحقيقية بتتسجّل في `hyperparameters.json` (`duration_s`) بعد أول run):**
| Run | وقت/epoch على T4 (تقدير) | 50 epochs (تقدير) |
|---|---|---|
| baseline (s, 640) | ~3–6 دقايق | ~2.5–5 ساعات |
| (a) m | ~5–8 | ~4–7 |
| (b) s, 1024 | ~7–12 | ~6–10 |
| (c)/(d1) | زي الـ baseline | ~2.5–5 |
| (d2) | الـ baseline +10–20% | ~2.5–6 |
سبب الأرقام: الـ train ~9,575 صورة، ~31% منها 2016x1512؛ Colab المجاني ~2 vCPU فغالبًا الـ dataloader (فك JPEG + mosaic) هو عنق الزجاجة. **معنى الجدول:** كل التجارب مع بعض (>25 ساعة تقدير) مش هتخلص في session مجانية → الأولوية: baseline ثم (a) ثم (d1)/(c)؛ (b) بالأدلة. فكرة مش مطبّقة (خارج النطاق لأنها بتعمل dataset مشتق): نسخة pre-resized من الداتا (ضلع طويل ≤1024) كانت هتسرّع الـ dataloader جدًا — لو الوقت بقى مشكلة، ده اقتراح للـ coordinator/Hady.

**الـ smoke test المحلي (مهم: ده مش تدريب حقيقي):**
- `mode=local` → Profile=smoke: subset 24/8 صورة، `yolo11n.pt` (cached محليًا في `_local/models/`) للـ baseline، `yolo11s.pt` (اتحمّل من الـ release) لتجربة (a)، imgsz 320 (416 لتجربة b)، epoch واحد، CPU، `workers=0`.
- نفّذت النوتبوك كامل بـ `jupyter nbconvert --to notebook --execute` → **بدون أي error**، الـ executed copy في `_local/_executed_03.ipynb`.
- اتأكد فعليًا من كل خطوة: train → val صريح → حفظ weights → `hyperparameters.json` → صف `experiments.csv` (عن طريق `experiments.py` بتاع Essa — `experiments_backend()` رجّع "experiments.py (Essa)") → resume بعد قطع محاكى → `select_best` → curves + diagnosis → `models/best.pt`.
- **الأرقام دي smoke فقط (epoch واحد على 24 صورة) — مفيهاش أي دلالة، ومتقارنش بيها أي موديل:**

**local sample test (32 images: 24 train + 8 val، CPU) — SMOKE، مش نتائج موديل:**

| run | model | imgsz | batch | epochs | best_epoch | val_P | val_R | val_mAP50 | val_mAP50-95 | مدة (ث) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke_baseline_s_640` | yolo11n.pt | 320 | 8 | 1 | 1 | 0.0128 | 0.3373 | 0.0648 | 0.0267 | 55 |
| `smoke_exp_a_m_640` | yolo11s.pt | 320 | 8 | 1 | 1 | 0.8736 | 0.0714 | 0.0238 | 0.0074 | 42 |
| `smoke_exp_b_s_1024` | yolo11n.pt | 416 | 8 | 1 | 1 | 0.3342 | 0.1429 | 0.1277 | 0.0690 | 50 |
| `smoke_exp_c_aug_photometric` | yolo11n.pt | 320 | 8 | 1 | 1 | 0.4815 | 0.1287 | 0.0884 | 0.0512 | 28 |
| `smoke_exp_d1_cls1.0` | yolo11n.pt | 320 | 8 | 1 | 1 | 0.0129 | 0.3532 | 0.0460 | 0.0266 | 38 |
| `smoke_exp_d2_rfs` | yolo11n.pt | 320 | 8 | 1 | 1 | 0.7387 | 0.0714 | 0.0564 | 0.0160 | 37 |
| `smoke_resume_demo` | yolo11n.pt | 320 | 8 | 2 | 2 | 0.0051 | 0.4048 | 0.0983 | 0.0466 | 54 |

> ملاحظة أمانة: تشغيل النوتبوك مرتين (الأولى والتانية بعد تعديلات صغيرة): 6 runs من 7 رجّعت **نفس الأرقام بالظبط**، لكن `smoke_baseline_s_640` (أول run في كل تشغيل) اديّت `val_mAP50-95=0.0036` في الأول و`0.0267` في التاني (الجدول فوق هو التشغيل التاني). السبب **مش مؤكد** (محتمل إنه أول run في الـ process/نواتج cache الـ labels أول مرة، وده مجرد تخمين مني). مع epoch واحد و24 صورة الأرقام كلها ضوضاء — مش بنبني عليها أي قرار.

- الموديل المختار في الـ smoke (`smoke_exp_b_s_1024 — أعلى val mAP50-95 بين الـ smoke runs (0.0690)، (تخمين مني إنه ضوضاء؛ imgsz كان 416 مش 320 فالمقارنة أصلًا مش متكافئة)`) اتنسخ لـ `_local/models/best.pt` (+ `best_selection.json` علّم `smoke: true`) — **ده موديل smoke مش حقيقي**، متاح لـ Essa تجرّب بيه 02B محليًا. الـ `models/best.pt` الحقيقي (على Drive/المشروع) **ما اتلمسش وما اتعملش**.
- **الـ unit tests:** `python -X utf8 tests/test_omar_train_utils.py` → **8 tests passed** (التشخيص ×4، `select_best`، RFS، رفض hyp غلط، fallback الـ experiments).
- **التدريب الكامل (baseline 50 epoch على 9,575 صورة وتجارب a–d): ❌ لم يُشغَّل.** أي رقم mAP حقيقي: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل قابلتني وحلّيتها:**
- أول تشغيل للنوتبوك بدا "معلّق" (أول epoch أخد دقايق): السبب إن CPU الجهاز كان ~92% مشغول لأن Essa بتشغّل نوتبوك 02B بالتوازي — مش bug، مجرد ضغط. لما خلصوا، التشغيل التاني للنوتبوك خلص في حوالي 7 دقايق (7 استدعاءات `train_run` + resume؛ مجموع `duration_s` ≈ 302 ثانية) — التشغيل الأول تحت الضغط كان أطول بكتير (لم أقِس بدقة).
- **label الـ log التلقائي:** `logger.configure(cfg)` كان بيكتب "local sample test (200 images)" وأنا عملت smoke على 32 صورة بس. **الحل:** `logger.configure(cfg, sample_n=profile.n_train + profile.n_val)` في الـ smoke.
- **أخطاء ذنبي:** لما اختبرت الـ pipeline الأول سيبت runs اختبار (`smoke_t2`, `smoke_oom_early`, `smoke_oom_late`) في `_local/runs/` وEssa استخدمتها في تجربة 02B المحلية؛ بعدين أنا مسحتها (وصفوفها من `_local/reports/csv/experiments.csv`) وأنا بنضّف قبل التشغيل النهائي — من غير ما أنبّهها الأول. نواتج Essa نفسها (confusion/errors CSVs لـ `smoke_t2`/`smoke_oom_late`) ما اتلمستش لكن الأوزان اللي بتشاور عليها راحت؛ البديل دلوقتي `_local/models/best.pt` والـ runs الجديدة `smoke_*` (انظر تقرير الـ coordinator). درس: ما أمسحش حاجة ممكن حد تاني بيستخدمها من غير ما أبلّغ.
- سميت runs الـ smoke بنفس الأسماء الاسمية (`smoke_baseline_s_640`) رغم إنها بتتدرّب على موديل n وimgsz 320 — ده مقصود لتبقى نفس الخلايا، وبيتوضّح في عمود `notes` وprefix `smoke_` (مش بنخبّي).

---

### Task 7 — (اختياري) YOLO11-seg

**الحالة: ❌ not done — بيتعمل بس لو فاضل وقت بعد ما الـ detection يخلص.** مفيش كود اتنفّذ ولا أرقام.
الفكرة (مكتوبة كـ markdown في آخر النوتبوك، **لم تُجرَّب**): الـ polygons موجودة في JSON الأصلي لكن الـ dataset المتجمّد boxes بس، فالـ seg محتاج dataset مشتق جديد بصيغة `class_id x1 y1 … xn yn` (إحداثيات polygon معيارية) بنفس `split_manifest.csv` (عشان مفيش leakage) وبعد تطبيق نفس قواعد الـ cleaning على الـ polygon، وبعدين `YOLO("yolo11s-seg.pt").train(data=<seg yaml>)`، وساعتها `copy_paste` يبقى له معنى. **ماجرّبتش أي حاجة من ده.**

---

## 4) الملفات اللي طلّعتها

| الملف | فيه إيه |
|---|---|
| `src/train_utils.py` | كل منطق التدريب: dataset/GPU/weights/smoke subset/Profile، `train_run`, `resume_run`, `list_runs`, `record_experiment`/`read_experiment_table`، `select_best`، `plot_training_curves`, `diagnose_training`, `curves_and_diagnosis`، خيارات الـ imbalance/augmentation (`IMBALANCE_OPTIONS`, `AUG_PRESETS`, `repeat_factor_table`, `build_rfs_dataset`)، و`small_object_report`/`imgsz_recommendation`/`read_insights`. |
| `notebooks/03_Omar_Training.ipynb` | النوتبوك الرفيع (المصدر: `notebooks/_build_03_omar_training.py`). |
| `tests/test_omar_train_utils.py` | 8 unit tests (من غير تدريب). |
| `docs/03_Omar_LOG.md` | اللوج ده. |
| (يتولّد وقت التشغيل) `runs/<run>/` | `weights/{best,last}.pt`، `results.csv`, `args.yaml` (ultralytics)، `hyperparameters.json` (بتاعي: كل المعاملات + env + OOM + نتايج val + per-class)، `final_val/`. |
| (يتولّد) `reports/csv/experiments.csv` | صف لكل run (schema: `run_name,model,imgsz,batch,epochs,patience,aug_notes,imbalance_notes,seed,best_epoch,val_*,test_*,weights_path,notes`) — `test_*` فاضية عندي. |
| (يتولّد) `reports/charts/training_curves_<run>.png` | منحنيات الـ run. |
| (يتولّد) `models/best.pt` + `models/best_selection.json` | الموديل المختار + سبب الاختيار + الترتيب الكامل. |
| (يتولّد) `data_work/omar_rfs/{train_rfs.txt,data_rfs.yaml}` | قايمة RFS (مسارات مطلقة لـ `/content/dataset` — بتتعمل من جديد كل session). |
| (محلي فقط) `_local/_executed_03.ipynb`, `_local/runs/smoke_*`, `_local/models/best.pt`, `_local/models/pretrained/yolo11s.pt` | نواتج الـ smoke. |

## 5) إزاي تعيد الشغل ده من الأول على Colab

1. ارفع مجلد المشروع على Drive (`MyDrive/car_damage_project/`) والـ `dataset.zip` (من Hady) موجود فيه. شغّل 01 (Hady) و02A (Essa) الأول (02A بيطلّع `reports/insights_for_training.md`).
2. افتح `notebooks/03_Omar_Training.ipynb` على Colab، `Runtime → Change runtime type → T4 GPU`.
3. شغّل خلايا 1–4 (setup، GPU check، dataset، الإعدادات). لو الـ GPU check وقف → غيّر الـ runtime.
4. خلية الـ **baseline** (الوحيدة اللي علامتها `True`). راقب `epoch/…` وبعد ما يخلص شوف الـ curves والتشخيص.
5. للتجارب: غيّر علامة `RUN["a_model_m"]` (أو b/c/d1/d2) لـ `True` وشغّل خليتها **وحدها** (واحدة واحدة). (b): شغّل خلية التوصية الأول؛ (c): اختار `AUG_CHOICE`.
6. **لو الـ session اتقطعت:** خلية 1 + خلية الـ dataset، ثم اكتب اسم الـ run في `RESUME_NAME` في خلية Resume وشغّلها. أي تجربة خلصت قبل كده بتتعدّى أوتوماتيك.
7. خلية **select-best** → `models/best.pt` (بالـ val). ثم curves وجدول التجارب.
8. بعدها 02B (Essa) على `models/best.pt`.

## 6) مفاهيم لازم تفهمها

- **Transfer learning / pretrained weights:** بدل ما نبدأ من weights عشوائية، بنبدأ من `yolo11s.pt` المدرّب على COCO (80 class). الطبقات الأولى اتعلّمت حواف وخامات وأشكال عامة بتنفع لأي صور؛ بنعيد تدريب الـ head (7 classes جديدة) وبنعمل fine-tune للباقي. النتيجة: تقارب أسرع بكتير وبداتا أقل. (ultralytics بيطبع "Transferred 499/499 items" لما بينقل الأوزان.)
- **YOLO11 architecture (high level):** (1) **Backbone**: `Conv` متتالية (stride 2) + blocks `C3k2` (نسخة أخف من CSP) + `SPPF` (تجميع متعدد المقاييس سريع) + `C2PSA` (attention خفيف) بتطلّع feature maps بدقات مختلفة. (2) **Neck**: `Upsample` + `Concat` بيدمج الـ features العميقة (دلالة قوية، دقة قليلة) مع الضحلة (تفاصيل) — زي FPN/PAN. (3) **Head** (`Detect`): *anchor-free*، decoupled (فرع للـ box وفرع للـ class)، على 3 scales (stride 8/16/32): الصغير للأجسام الصغيرة والكبير للكبيرة. الـ loss = box (IoU-based) + cls (BCE) + dfl (توزيع حدود الـ box). الأحجام n/s/m/l/x بتختلف في العمق/العرض (n≈2.6M parameters، المطبوع من الـ smoke run).
- **epochs / batch / patience / early stopping:** epoch = مرور كامل على الـ train. batch = عدد الصور في كل خطوة تحديث (أكبر = gradient أنعم + VRAM أكتر؛ 16 على T4 مقبول). patience = لو الـ metric (mAP50-95 على val) ماتحسّنش N epochs يوقف التدريب → يمنع overfitting وبيوفّر وقت Colab. مثال: patience=10 وأحسن epoch=30 → يوقف عند 40.
- **imgsz والأجسام الصغيرة:** الصورة بتتصغّر (الضلع الطويل = imgsz). صورة 2016x1512 على 640 بتصغر ~3.15x، فضرر 60px بيبقى ~19px — قريب من حد الاختفاء. imgsz أكبر (1024) بيحافظ على تفاصيل أكتر لكن بيكلّف تقريبًا (1024/640)² ≈ 2.56x حسابًا (وقت وVRAM). مثال: box 40x40 على صورة 1280 → 20x20 عند 640، و32x32 عند 1024.
- **Augmentation:** تغيير الصور عشوائيًا وقت التدريب عشان الموديل يعمّم: **mosaic** (4 صور في صورة واحدة → أجسام بأحجام/سياقات متنوعة، ومفيد جدًا، بنقفله آخر 10 epochs عشان الصور الطبيعية)، **HSV** (تغيير لون/تشبّع/سطوع → ضلمة/لمعان/ألوان عربيات)، **scale/translate**، **fliplr**، **mixup** (دمج صورتين). أكتر من اللازم بيضر (ممكن يخفي ضرر صغير).
- **Overfitting vs Underfitting + إزاي تقرا الـ curves:** overfitting = الموديل حافظ الـ train (train loss ↓) وبيعمّم أسوأ (val loss ↑ بعد نقطة، mAP على val بيقف/ينزل). underfitting = حتى الـ train مش متعلم كفاية (loss عالي ومش بينزل، mAP واطي، أو لسه طالع في آخر epoch). العلاج: overfitting → augmentation/regularization/داتا/early stopping؛ underfitting → موديل أكبر/epochs أكتر/lr مناسب. ⚠️ الـ train loss عندنا بيتحسب مع augmentation فبيبقى أعلى من val في الأول — طبيعي.
- **AMP (Automatic Mixed Precision):** حسابات بـ float16 حيث ينفع وfloat32 حيث لازم (مع loss scaling): أسرع ~1.5–2x على T4 وبياخد VRAM أقل بدقة تقريبًا زي بعض. ultralytics بيعمل "AMP check" في البداية.
- **Resume:** `last.pt` بيحتوي weights + optimizer + EMA + رقم الـ epoch، فـ `resume=True` بيكمّل بالظبط من حيث وقف (مش بيبدأ epochs من الأول).
- **ليه نختار بالـ val مش الـ test:** الاختيار نفسه "بيتعلّم" من البيانات اللي بنختار بيها؛ لو اخترنا بالـ test، الـ test مبقاش بيانات "ما شافهاش أي قرار". مثال: جرّبنا 20 إعداد واخترنا أحسنهم على test → رقم test بيطلع أعلى جزئيًا بالحظ. فنستخدم val للاختيار ونفتح test مرة واحدة.
- **mAP50 vs mAP50-95:** AP = مساحة تحت منحنى precision-recall للـ class؛ mAP متوسطها على الـ classes. mAP50: الـ detection صح لو IoU ≥ 0.5. mAP50-95: متوسط على IoU 0.5→0.95 (بخطوة 0.05) → بيكافئ دقة الـ box. مثال: موديل بيلقط الضرر بـ box "تقريبي" بيبقى mAP50 عالي وmAP50-95 أقل.
- **Class imbalance (تقنيات):** (1) **loss re-weighting** (focal loss/class weights — مش متاح out-of-the-box في ultralytics؛ `cls` gain بيزوّد وزن الـ classification عمومًا بس)، (2) **resampling**: oversampling للـ rare (Repeat Factor Sampling — اللي عملناه) أو undersampling للشائع، (3) **augmentation موجّهة** (copy-paste للـ rare — محتاج segments)، (4) **threshold/score tuning لكل class** وقت الـ inference، (5) تحليل per-class بدل mAP الكلي. تقييم ده بيتم بـ per-class AP (Essa). المخاطرة في oversampling: الموديل يحفظ الصور المتكررة (overfitting على الـ rare) — لذلك max_repeat=3.

## 7) أسئلة متوقعة في المناقشة + إجاباتها

1. **ليه YOLO11s كـ baseline مش n أو m؟** s توازن بين السرعة والدقة وتتدرب على T4 في وقت معقول؛ n ممكن يكون ضعيف على الأضرار الدقيقة، m أبطأ. جرّبنا m كتجربة (a) بعد ما نعرف نتيجة s — القرار بيتاخد من الأرقام مش بالتخمين.
2. **ليه epochs=50 و patience=10؟** transfer learning بيقارب بسرعة، الـ session المجانية محدودة، والـ early stopping بيوقف لما الـ val mAP50-95 يثبت. الـ default (100/50) كان هياخد ضعف الوقت أو أكتر. قيمة تقديرية والمنحنيات هي اللي تأكدها.
3. **إزاي عرفت إن الموديل overfit أو underfit؟** من الـ curves: val loss بيطلع بعد قاع مع نزول train loss (overfitting)، أو الاتنين عاليين/لسه بينزلوا و mAP لسه طالع في آخر epoch (underfitting/under-trained). `diagnose_training` بيكتب ده بالأرقام لكن heuristic ومش بدل النظر في الرسم. *(النتايج الحقيقية بعد Colab.)*
4. **ليه اخترت الموديل بالـ val مش الـ test؟** عشان الـ test يفضل امتحان نهائي نظيف؛ لو اخترنا بيه تحصل selection bias والرقم يتفاءل. الدالة نفسها بترفض أعمدة test.
5. **ليه mAP50-95 معيار الاختيار؟** لأنه بيقيس دقة الـ box عبر IoU متعدد ومش بيتشبّع زي mAP50، وهو نفس معيار ultralytics للـ best.pt. والـ tie-break بـ mAP50 ثم recall، ولو الفرق <0.005 بنعتبره ضوضاء.
6. **إزاي تتعامل مع إن `scratch` 6.6x أكتر من `broken_glass`؟** جرّبنا اتنين: `cls` gain (loss-level، غير مباشر)، وRepeat Factor Sampling (data-level، تكرار صور الـ rare). بنقيّم الأثر بـ per-class AP/recall مش بالـ mAP الكلي بس. وصراحةً مفيش وصفة مضمونة — لازم نقارن الأرقام.
7. **ليه تغيير واحد في كل تجربة؟** عشان نعرف أي تغيير هو سبب الفرق. لو غيّرنا model وimgsz مع بعض ومفيش فرق/فيه فرق، مش هنعرف مين السبب. (استثناء معلن: لو الـ batch اتنصّف أوتوماتيك.)
8. **ليه ماجرّبتش imgsz=1024 دايمًا؟** تكلفته ~2.5x. بنجرّبه بس لو الأدلة (insights Essa + نسبة الصغير + miss rate per size في 02B) بتقول إن الأجسام الصغيرة بتضيع. في العينة 17.5% صغير عند 640 (<20% العتبة بتاعتنا) — على الداتا الكاملة ممكن يختلف.
9. **لو الـ Colab اتقطع؟** `last.pt` بيتحفظ على Drive كل epoch، و`resume_run` بيكمّل من آخره. جرّبنا الآلية محليًا بقطع محاكى. وأي تجربة خلصت بتتعدّى أوتوماتيك.
10. **الـ flip ممكن يبوّظ الـ labels؟** مش مع classes أنواع الضرر الحالية (مش بتعتمد على اليمين/الشمال). كان هيبقى مشكلة لو عندنا left/right lamp أو نصوص — وقتها `fliplr=0`.
11. **إيه اللي *ماتعملش*؟** التدريب الكامل وكل التجارب (محتاجة T4)، اختبار OOM حقيقي على CUDA، YOLO11-seg، وأي رقم mAP حقيقي. اللي اتعمل: الكود + smoke حقيقي على CPU + unit tests.

## 8) حاجات لسه مفتوحة

- **التدريب الكامل لم يتشغّل** — كل أرقام mAP الحقيقية و"شرح الـ curves" الحقيقي: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.
- **أوقات الـ epoch مقدّرة** (جدول Task 6) — لازم تتقاس على أول run حقيقي ونعدّل `EPOCHS` لو لزم.
- **OOM halving اتجرّب بمحاكاة فقط** (مفيش CUDA)؛ سلوكه مع OOM حقيقي لسه لازم يتأكد على Colab.
- **قرار يخص الـ imbalance:** عتبة `t=0.25` و`max_repeat=3` للـ RFS و"20%" لتوصية imgsz كلها اختيارات مني — تتراجع بعد نتايج الـ baseline.
- **اقتراح للـ coordinator/Hady (مش مطبّق):** نسخة pre-resized من الداتا لتسريع الـ dataloader لو الوقت بقى عنق الزجاجة (بيعمل dataset مشتق، فمحتاج موافقة).
- **تجربة combo** (أحسن إعداد من كل تجربة مع بعض) مش موجودة؛ تتضاف بعد نتايج a–d.
- **Hady (مفتوح من لوجه):** قرار الـ 16 صورة التالفة و249 صورة manual-review (`drop_image_on_review`) بيأثر على حجم الـ train اللي هتتدرب عليه.
- **مسار YOLO11-seg:** not done (only if time allows after detection).
- مسحت runs اختبار Essa بالغلط (انظر Task 6) — محتاج تنسيق: Essa تستخدم `_local/models/best.pt` / `_local/runs/smoke_*` الجداد.

<!-- ↓↓↓ من هنا النوتبوك بيضيف نتايج Colab تلقائيًا عن طريق log_result ↓↓↓ -->


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 11:07

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 11:21

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 11:21

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 11:22

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 11:23

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 16:14

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 16:27

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Dataset جاهز (counts per split)
> المصدر: **FULL RUN (Colab)** — 2026-12-01 00:47

| split   |   images |   labels |
|:--------|---------:|---------:|
| train   |     9576 |     9576 |
| val     |     2050 |     2050 |
| test    |     2054 |     2054 |


### 📊 نتيجة تلقائية — Baseline (yolo11s / 640 / batch16)
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

| run_name       | status   |   best_epoch |   batch_used |   val_precision |   val_recall |   val_map50 |   val_map50_95 |   duration_s |
|:---------------|:---------|-------------:|-------------:|----------------:|-------------:|------------:|---------------:|-------------:|
| baseline_s_640 | finished |           45 |           16 |          0.5746 |       0.4825 |       0.489 |         0.3062 |      11093.7 |


### 📊 نتيجة تلقائية — Baseline — curves + diagnosis
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

الصورة: /content/drive/MyDrive/car_damage_project/reports/charts/training_curves_baseline_s_640.png

- مفيش إشارة واضحة لـ overfitting من الـ loss: الـ val loss الكلي أدنى قيمة 5.060 عند epoch 46، وآخر قيمة 5.089 (فرق 0.6%، العتبة بتاعتنا 5% بعد >=3 epochs من القاع). ده مش إثبات إن مفيش overfitting، بس الـ curves الحالية مش بتوضّحه.
- نسبة val/train loss في آخر epoch = 1.30: الفجوة مش كبيرة. (تنبيه: الـ train loss محسوب مع augmentation/mosaic فبيبقى أعلى من الطبيعي، فرقم أقل من 1 أو قريب منه مش غريب.)
- أحسن val mAP50-95 = 0.3059 (mAP50 في نفس الـ epoch = 0.4888) عند epoch 45.


### 📊 نتيجة تلقائية — Experiment (b) — توصية imgsz
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

|   imgsz |   n_boxes |   median_side_px |   pct_small(<32px) |   pct_tiny(<16px) | recommend_1024   |
|--------:|----------:|-----------------:|-------------------:|------------------:|:-----------------|
|     640 |     24787 |            103.1 |               15.8 |               5.1 | False            |
|    1024 |     24787 |            165   |                7.6 |               1.5 | False            |


### 📊 نتيجة تلقائية — Resume: baseline_s_640
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

| run_name       | status   | note                  |
|:---------------|:---------|:----------------------|
| baseline_s_640 | finished | skipped (خلص قبل كده) |


### 📊 نتيجة تلقائية — اختيار أحسن موديل (val only)
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

| run_name       | model      |   imgsz |   batch |   best_epoch |   val_precision |   val_recall |   val_map50 |   val_map50_95 |
|:---------------|:-----------|--------:|--------:|-------------:|----------------:|-------------:|------------:|---------------:|
| baseline_s_640 | yolo11s.pt |     640 |      16 |           45 |         0.57457 |      0.48253 |     0.48902 |        0.30621 |


### 📊 نتيجة تلقائية — best.pt
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

selected=baseline_s_640 | val_map50_95=0.3062 | path=/content/drive/MyDrive/car_damage_project/models/best.pt


### 📊 نتيجة تلقائية — Curves + diagnosis للموديل المختار (baseline_s_640)
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

الصورة: /content/drive/MyDrive/car_damage_project/reports/charts/training_curves_baseline_s_640.png

- مفيش إشارة واضحة لـ overfitting من الـ loss: الـ val loss الكلي أدنى قيمة 5.060 عند epoch 46، وآخر قيمة 5.089 (فرق 0.6%، العتبة بتاعتنا 5% بعد >=3 epochs من القاع). ده مش إثبات إن مفيش overfitting، بس الـ curves الحالية مش بتوضّحه.
- نسبة val/train loss في آخر epoch = 1.30: الفجوة مش كبيرة. (تنبيه: الـ train loss محسوب مع augmentation/mosaic فبيبقى أعلى من الطبيعي، فرقم أقل من 1 أو قريب منه مش غريب.)
- أحسن val mAP50-95 = 0.3059 (mAP50 في نفس الـ epoch = 0.4888) عند epoch 45.


### 📊 نتيجة تلقائية — experiments.csv (val metrics فقط — test بتملاه Essa في 02B)
> المصدر: **FULL RUN (Colab)** — 2026-12-01 04:01

| run_name       | model      |   imgsz |   batch |   epochs |   best_epoch |   val_precision |   val_recall |   val_map50 |   val_map50_95 | notes    |
|:---------------|:-----------|--------:|--------:|---------:|-------------:|----------------:|-------------:|------------:|---------------:|:---------|
| baseline_s_640 | yolo11s.pt |     640 |      16 |       50 |           45 |         0.57457 |      0.48253 |     0.48902 |        0.30621 | baseline |
