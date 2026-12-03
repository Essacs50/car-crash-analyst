# PROJECT_LOG — AI Car Crash Analyst (لوج المنسّق)

> اللوج ده بيكتبه المنسّق (Claude Code). بيغطي: الخط الزمني، التسليمات بين الأعضاء، التعارضات وإزاي اتحلّت، البيئة والـ versions، وجدول ملخص نهائي.
> **قاعدة:** مفيش أي رقم هنا من غير مصدر. أي رقم من التشغيل الكامل على Colab مكتوب `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`. الأرقام المحلية معلّمة بوضوح.
> **حالة المشروع:** كل الكود والنوتبوكات جاهزة ومتجرّبة **محليًا على عينة صغيرة (191 صورة)**. **ولا تدريب كامل ولا تقييم كامل اتعملوا** (مفيش GPU هنا، والتشغيل الحقيقي على Colab).

## 1. الخط الزمني (24–25 نوفمبر 2026)

| # | المرحلة | اللي حصل |
|---|---|---|
| 1 | Setup (المنسّق) | قراءة الـ spec، فحص الداتا الحقيقية، تثبيت `ultralytics gradio imagehash iterative-stratification pyyaml tabulate`. إنشاء هيكل المشروع و`config.yaml` (قسمي `colab` و`local`) و`src/common.py` و`src/logger.py` و`docs/_team_brief.md`. |
| 2 | Hady + Saudi بالتوازي | Hady: data engineering. Saudi: تطبيق Gradio بـ `yolo11n.pt` (مش بيعتمد على أحد). |
| 3 | Hady يسلّم (جولة 1) | كود الداتا + نوتبوك 01 + scan كامل للـ annotations. طلع 3 قرارات محتاجة المستخدم (انظر القسم 3). |
| 4 | Essa + Omar بالتوازي | بعد تسليم Hady (محتاجين الـ sample dataset). Essa: تحليل وتقييم. Omar: تدريب + smoke test. |
| 5 | قرار المستخدم | استبعاد الصور التالفة وصور الـ boxes اللي محتاجة مراجعة، quarantine بدل الحذف، فحص الأزواج المتشابهة. |
| 6 | Hady (جولة 2) | تنفيذ القرار + export كامل محلي + validation كامل. اتعتمد كـ Final Dataset. |
| 7 | Saudi / Essa / Omar يسلّموا | تقارير نهائية (تفاصيلها في لوج كل عضو). |
| 8 | التحقق النهائي (المنسّق) | إعادة تشغيل الـ 5 نوتبوكات بالترتيب على العينة بعد الداتا الجديدة، `yolo val`، اختبارات التطبيق، مراجعة اللوجات. |

## 2. التسليمات بين الأعضاء (handoffs)

| من → إلى | اللي اتسلّم | ملاحظات |
|---|---|---|
| المنسّق → الكل | `config.yaml`, `src/common.py`, `src/logger.py`, `docs/_team_brief.md` | `logger` بيعلّم تلقائيًا: local ⇒ `local sample test (N images)`، Colab ⇒ `FULL RUN (Colab)` |
| Hady → Essa, Omar | عقد الـ export: `images/{train,val,test}`, `labels/...`, `data.yaml`, `data_work/*.csv` | الـ `data.yaml` بـ `path` مطلق ويتعاد توليده بعد الفك (`write_data_yaml`) |
| Essa → Omar | `src/experiments.py` (`upsert_row`, `read_experiments`) + `reports/insights_for_training.md` | سكيما `experiments.csv` متفق عليه. Omar عنده fallback محلي بنفس السكيما |
| Omar → Essa | أوزان smoke (`_local/models/best.pt`) لاختبار 02B محليًا | الأوزان smoke بس، مش موديل حقيقي |
| Omar → Saudi | `models/best.pt` + imgsz النهائي | لسه ⏳ (هيتعمل على Colab). لو imgsz ≠ 640 → `app/app_config.json` |

## 3. التعارضات والقرارات

| الموضوع | اللي حصل | الحل |
|---|---|---|
| **صور فيها box للمراجعة** | الـ spec حرفيًا: "استبعد الـ box". Hady استبعد الصورة كلها (249 صورة، ~1.8%) لأن حذف الـ box بس هيخلّي الضرر background في التدريب. | المستخدم **أكّد** استبعاد الصورة كلها. `cleaning.partial_image_policy: drop_image_on_review`. |
| **16 JPEG تالفة** | سؤال: نستبعد ولا نصلّح. | المستخدم قرر **استبعاد**. |
| **"انقل" للـ quarantine** | المستخدم قال "انقلها"، والـ spec بيمنع تعديل الداتا الأصلية. | **نسخ** مش نقل (الأصل ما اتلمسش، 13,945 ملف لسه موجودين). |
| **158 زوج borderline** | الفحص الأوتوماتيك (SSIM/ORB/pHash) مش موثوق: من 20 "تكرار" 6 غلط، ومن 53 "مش تكرار" 17 تكرار فعلي. | حُكم بالعين على كل الأزواج (16 contact sheet): 74 تكرار فعلي (اتدمجوا)، 84 لأ. القرارات في `borderline_overrides.csv` (لازم يترفع مع المشروع). |
| **أوزان Essa اتمسحت** | Omar مسح بالغلط أوزان smoke كانت Essa بتختبر عليها 02B محليًا. | النتايج والرسومات سليمة؛ التحقق النهائي أعاد 02B على `_local/models/best.pt` (ناجح). |
| **اختبار تطبيق فشل (16/17)** | `test_class_names_from_model` كان بيفترض موديل COCO الجاهز، لكن الـ resolver لقى smoke `best.pt` (7 كلاسات). | غيّرت الاختبار ليقبل الحالتين (المنسّق). بعدها 17/17. ده تعارض في افتراض الاختبار، مش bug في التطبيق. |
| **الـ sample dataset المشترك قديم** | Hady ما جدّدوش (طلبت منه الاستئذان). | المنسّق أعاد توليده بتشغيل نوتبوك 01 (جزء من التحقق النهائي). |
| **`common.py` اتعدّل** | Hady ضاف `quarantine_dir` في `PATH_KEYS` (ملف المنسّق). | مقبول، مسجّل هنا. |
| **`config.yaml` اتعدّل** | ضافوا: Hady (`background_policy`, `partial_image_policy`, `quarantine_dir`) و Essa (`size_buckets_rel`). | مقبول، كلها مسجّلة في لوج كل عضو. |

## 4. البيئة والـ versions (الجهاز المحلي، مش Colab)

- Windows 11، Python 3.13.1، **مفيش GPU** (كل الاختبارات CPU).
- `ultralytics 8.4.218`، `gradio 6.32.0`، `torch 2.15.0+cpu`، `torchvision 0.29.2`، `numpy 2.5.4`، `pandas 2.2.3`، `imagehash 4.3.2`، `iterative-stratification 0.1.9`، `opencv-python 4.13.0.92`.
- Colab هتطبع versions الحقيقية في الخلية الأولى لكل نوتبوك. فرق نسخة PIL/imagehash ممكن يغيّر pHash شوية فالـ groups ممكن تختلف قليلًا على Colab.
- ملاحظة بيئة: مسار المشروع فيه حروف عربية، كل الأوامر اشتغلت بـ `python -X utf8`.

## 5. نتايج التحقق النهائي (المنسّق) — محلي، على العينة

| الفحص | النتيجة |
|---|---|
| تشغيل 01 → 02A → 03 → 02B → 04 بالترتيب (`jupyter nbconvert --execute`، mode=local) | **الخمسة exit=0 بدون errors** (78 / 57 / 324 / 114 / 102 ثانية) |
| `final_validation_report.csv` للعينة بعد إعادة التوليد (191 صورة، 429 box) | كل الفحوصات PASS |
| `yolo val` على `data.yaml` المتولّد، بأوزان smoke | اشتغل (mAP50-95 = 0.007، **ده noise مش نتيجة موديل**) |
| `app/test_app.py` | 17/17 بعد تصحيح افتراض الاختبار |
| ارتباط `log_result` بالملفات | كل نوتبوك بينادي `log_result` باسم صاحبه فقط (Hady 26، Essa 16+12، Omar 9، Saudi 6) |
| اللوجات الأربعة | كل الأقسام المطلوبة موجودة، 10–12 سؤال مناقشة في كل لوج، مفيش TODO/TBD، فقط علامات `⏳` المقصودة |

> كل ما سبق **محلي على عينة صغيرة**، وبيثبت إن الـ pipeline شغال، **مش** إن الموديل كويس.

## 6. جدول الملخص: كل عضو سلّم إيه + الأرقام النهائية

| العضو | اللي سلّمه | أرقام حقيقية متاحة دلوقتي | أرقام Colab |
|---|---|---|---|
| **Hady** | `src/` (data_prep, dup_detect, split, export_dataset, validate_export, pipeline, sample, full_scan, borderline_review)، نوتبوك 01، اختبارات حالات حدّية، لوج | Full local export (مش Colab): 13,945 صورة / 36,081 region → pool **13,680 صورة / 35,410 box**؛ استبعاد 265 (249 مراجعة + 16 تالفة)؛ split **9,576 / 2,050 / 2,054**؛ 13/13 فحص PASS؛ `dataset.zip` 2,268.7MB | ⏳ |
| **Essa** | `src/analysis.py`, `evaluation.py`, `experiments.py`، نوتبوك 02A و02B، لوج | Imbalance 6.76×؛ small boxes (<32²) 6.1% أصلي / 15.4% عند 640 / 7.4% عند 1024؛ 15.6% صور فيها ≥5 boxes (من full scan، مش Colab) | ⏳ (P/R/mAP لكل صنف، confusion، miss rate بالحجم) |
| **Omar** | `src/train_utils.py`، نوتبوك 03، 8 unit tests، لوج | smoke فقط (mAP noise 0.007–0.069)، **لا أرقام تدريب حقيقية** | ⏳ (baseline + تجارب a/b/c/d1/d2، `models/best.pt`) |
| **Saudi** | `app/` (app, inference, tests, requirements)، نوتبوك 04، README، `HF_SPACES_DEPLOY.md`، لوج | latency CPU تقريبي (متوسط 217ms على جهاز مشغول)، 12 فحص أخطاء PASS | ⏳ (latency T4، نتايج الاختبارات بالموديل الحقيقي) |
| **المنسّق** | `config.yaml`, `common.py`, `logger.py`, `HOW_TO_RUN_ON_COLAB.md`, `PROJECT_LOG.md` | القسم 5 | — |

### جدول النتايج النهائية (يتملى بعد Colab)

| المقياس | القيمة |
|---|---|
| Baseline `yolo11s` / 640 — val mAP50 / mAP50-95 | ⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab |
| أفضل run (val فقط) | ⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab |
| test mAP50 / mAP50-95 (مرة واحدة) | ⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab |
| Precision / Recall لكل صنف | ⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab |
| زمن الاستدلال T4 / CPU | ⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab |

## 7. حاجات لسه مفتوحة (لازم إنسان)

1. **تشغيل Colab بالترتيب** (الخطوات في `HOW_TO_RUN_ON_COLAB.md`) — ده اللي هيملى كل ⏳.
2. **مراجعة يدوية:** 253 box (249 صورة) في `quarantine/manual_review_box` مع overlays، و16 JPEG تالفة (ممكن تتصلّح بعد فحص بصري). صورتين من الأزواج المتشابهة حُكم عليهم بتأكيد أقل.
3. **النشر على Hugging Face Spaces:** ما اتنشرش حاجة. محتاج قرارك (حساب، token، عام/خاص) ومراجعة رخصة الداتا.
4. **شكل واجهة Gradio** ما اتشافش في متصفح (الـ pane رفض `127.0.0.1`). افتحه مرة بالعين.
5. **تقديرات الوقت على Colab مش مقاسة.** الـ baseline لوحده تقديره 2.5–5 ساعات، وممكن session المجانية تنقطع؛ فيه Resume. لو مش كفاية قلّل `EPOCHS` للكل.
6. **OOM-halving** اتجرّب بمحاكاة فقط، مش على CUDA حقيقي.
7. **اقتراح مش منفّذ:** نسخة مصغّرة من الداتا (الضلع الأطول ≤ 1024) لتسريع الـ dataloader على Colab — بتعمل داتا مشتقة فمحتاجة موافقتك.
8. **تجربة combo** و**YOLO11-seg** ما اتعملوش (الأخير اختياري بعد ما الـ detection يخلص).
9. **عتبات heuristics** (20% small boxes، RFS `t=0.25/max_repeat=3`، عتبات insights) تخمينات مسجّلة كده، وتتراجع بعد أول baseline.
10. **تنضيف محلي:** `_local/full_dataset_check/` (حوالي 4.5GB) و`_local/` عمومًا مش مطلوبين على Colab. ما اتمسحش حاجة، والمسح يحتاج إذنك.
11. **ملف `docs/_team_brief.md`** هو ملف عمل داخلي للفريق؛ ممكن يتشال قبل التسليم.
12. **حالة الداتا الأصلية:** ما اتعدّلتش. `archive` لسه 13,945 صورة.
