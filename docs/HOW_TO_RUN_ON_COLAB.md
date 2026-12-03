# HOW_TO_RUN_ON_COLAB — شغّل المشروع على Google Colab خطوة بخطوة

> **كل الأوقات في الجدول تقديرات، مش قياسات.** الشغل الكامل ما اتشغّلش على Colab لسه. الأرقام الحقيقية بتتكتب بنفسها في ملفات `docs/*_LOG.md` على Drive بعد كل نوتبوك (علامة `FULL RUN (Colab)`).

## 0. التحضير (مرة واحدة)

1. **اضغط الداتا الأصلية** `D:\رواد\T c 1\archive` في ملف `archive.zip` (حط محتويات الفولدر مباشرة: `image/`, `validation/`, `0Train_via_annos.json`, `0Val_via_annos.json`). ما تعدّلش على الأصل. الفولدرات `dataset and coco` و`dataset and sod` لو موجودة هتتجاهَل أوتوماتيك.
2. **ارفع فولدر `car_damage_project` كله** على `MyDrive/car_damage_project/` **ما عدا** فولدر `_local/` (ده نتايج اختبار العينة المحلية، حجمه كبير، وملوش لازمة على Colab).
   - **لازم يكون موجود:** `config.yaml`, `borderline_overrides.csv` (في الجذر — قرارات مراجعة الأزواج المتشابهة بالعين؛ من غيره النوتبوك بيرجع لحكم أوتوماتيكي أضعف)، `src/`, `notebooks/`, `app/`, `docs/`.
3. ارفع `archive.zip` في `MyDrive/car_damage_project/raw/archive.zip`.
4. افتح كل نوتبوك من Drive بـ "Open with → Google Colaboratory".

الخلية الأولى في كل نوتبوك بتعمل لوحدها: mount Drive، `pip install`، إضافة `src/` لـ `sys.path`، تحميل `config.yaml`، seed=42، وطباعة versions و`nvidia-smi`.

## الترتيب

| # | النوتبوك | Runtime | الوقت (تقدير) | اللي بيطلع |
|---|---|---|---|---|
| 1 | `01_Hady_Data_Engineering` | **CPU** | ~30–60 دقيقة (الـ hashing وقراءة 14k صورة) | `dataset.zip`, `data_work/*.csv`, `quarantine/`, `final_validation_report.csv` |
| 2 | `02A_Essa_Data_Analysis` | **CPU** | ~5–10 دقايق | `reports/csv/*`, `reports/charts/*`, `reports/insights_for_training.md` |
| 3 | `03_Omar_Training` | **T4 GPU** | baseline ~2.5–5 ساعات؛ كل تجربة إضافية ساعات (انظر الأسفل) | `runs/*`, `models/best.pt`, `reports/csv/experiments.csv` |
| 4 | `02B_Essa_Model_Evaluation` | **T4 GPU** | ~10–20 دقيقة | مقاييس val/test، confusion، أمثلة FP/FN |
| 5 | `04_Saudi_App` | T4 GPU (أو CPU) | ~10 دقايق + وقت اختبارك | رابط Gradio عام، `reports/csv/app_tests.csv` |

لو غيّرت Runtime: `Runtime → Change runtime type → T4 GPU` ثم شغّل النوتبوك من الأول. نوتبوكات 03 و02B بتوقف برسالة واضحة لو مفيش GPU.

## 1) `01_Hady_Data_Engineering` (CPU)

- **اللي بيحصل:** نسخ `archive.zip` من Drive إلى `/content/archive/` وفكّه (لو مش موجود بس)، تنضيف الـ boxes، كشف التكرار، split 70/15/15، export لـ `/content/dataset`، validation على الملفات المصدّرة، ثم zip إلى `MyDrive/car_damage_project/dataset.zip`.
- **الناتج المتوقع** (من التشغيل المحلي الكامل، مش Colab): 13,680 صورة (train 9,576 / val 2,050 / test 2,054) و35,410 box، و265 صورة في `data_work/quarantine/` (16 JPEG تالفة + 249 صورة فيها box للمراجعة). كل فحوصات `final_validation_report.csv` لازم تكون PASS. لو الأرقام اختلفت شوية على Colab (مثلًا بسبب فرق نسخة PIL/imagehash في الـ pHash) سجّل ده وما تعتبرهوش خطأ لو الـ validation نجح.
- **بعد ما يخلص:** الداتا متجمّدة. ما حدش يعدّل فيها من غير سبب مسجّل.
- **لو انقطع الاتصال:** شغّل الخلية الأولى تاني ثم كمّل. فك الـ zip والـ hashing بيتجاهلوا اللي اتعمل قبل كده (cache على Drive).
- **لو فيه خطأ اسم صنف غريب:** النوتبوك بيقف ويقولك الاسم. ما تضيفش mapping من عندك — ارجع للمشروع.

## 2) `02A_Essa_Data_Analysis` (CPU)

- بيفك `dataset.zip` إلى `/content/dataset` لو مش موجود، ويحسب كل الإحصائيات من الملفات المصدّرة.
- الملف اللي بعده بيعتمد عليه: `reports/insights_for_training.md` — **اقراه قبل تدريب Omar** (بيقول لو الأصناف النادرة أو الـ boxes الصغيرة تستدعي تجربة imgsz أكبر أو معالجة imbalance).
- لو انقطع: أعد التشغيل، بيعيد الحساب في دقايق.

## 3) `03_Omar_Training` (T4 GPU)

- **"Run all" بيشغّل الـ baseline بس:** `yolo11s.pt`, imgsz 640, batch 16 (بينزل تلقائي لو CUDA OOM), `EPOCHS=50`, `PATIENCE=10`, seed 42، والـ runs بتتحفظ مباشرة على Drive `runs/`.
- **التجارب الباقية** (a: yolo11m، b: imgsz 1024، c: augmentation، d1: cls gain، d2: Repeat Factor Sampling) بتتفعّل بتغيير `RUN[...]` لـ `True` في خلية الإعدادات وتشغيل خليتها بإيدك. ترتيب الأولوية لو الوقت ضيق: baseline ← (a) ← (d1)/(c). تجربة (b) بس لو `insights_for_training.md` وخلية التوصية بيقولوا كده.
- **تقدير الوقت لكل epoch على T4** مكتوب في جدول داخل النوتبوك وفي `03_Omar_LOG.md` — تقدير عام مش مقاس، والـ dataloader (2 vCPU + صور 2016×1512) غالبًا عنق الزجاجة. بعد أول run بصّ على `duration_s` في `hyperparameters.json` وعدّل `EPOCHS` **لكل التجارب** مش لواحدة بس (عشان المقارنة تفضل عادلة).
- **لو الـ session انقطعت:** ارجع شغّل الخلية الأولى، ثم **خلية Resume** (`YOLO('.../weights/last.pt').train(resume=True)`). الـ `last.pt` بيتحفظ على Drive كل epoch.
- **اختيار الأفضل:** خلية `select_best` بتختار بمقاييس **val فقط** وتنسخ النتيجة لـ `models/best.pt`. الـ test ما بيتلمسش هنا.
- **بعد ما يخلص:** لو أفضل `imgsz` مش 640، أنشئ `app/app_config.json` بـ `{"imgsz": <القيمة>}` عشان التطبيق يستخدمها.
- **اتأكد قبل الاستخدام:** الـ OOM-halving اتجرّب بمحاكاة فقط؛ ما اتجرّبش على CUDA حقيقي.

## 4) `02B_Essa_Model_Evaluation` (T4 GPU)

- **شغّله بعد ما 03 يخلص** (مش بالتوازي: `experiments.csv` ممكن يتلخبط لو اتكتب فيه من الاتنين في نفس اللحظة).
- بيقيس per-class P/R/mAP50/mAP50-95 على **val**، وعلى **test مرة واحدة بس** لكل أوزان. الحارس بيسجّل SHA-256 الأوزان في `reports/test_eval_done.json` على Drive وبيرفض التكرار. **ما تمسحش الملف ده.** لو فعلًا محتاج إعادة، لازم `ALLOW_RERUN=True` مع `RERUN_REASON` مكتوب.
- لو عايز تقيّم أوزان معيّنة: متغير البيئة `ESSA_WEIGHTS` بمسار الـ `best.pt` المطلوب.
- الخرج: confusion matrix، جداول الأخطاء، أمثلة FP/FN في `reports/charts/errors/`، وربط نسبة الـ misses بحجم الـ box (من أرقام 02A)، و`experiments.csv`.

## 5) `04_Saudi_App` (T4 أو CPU)

- بيحمّل `models/best.pt` (ولو مش موجود بيشتغل بـ `yolo11n.pt` الجاهز مع تحذير ظاهر "demo model").
- بيطلّع رابط Gradio عام (`share=True`) صالح طول ما الـ session شغالة، ويقيس زمن الاستدلال على GPU و CPU، ويشغّل اختبارات: صور غير مرئية، أضرار متعددة، من غير ضرر، وجودة منخفضة/مظلمة. النتايج في `reports/csv/app_tests.csv`.
- **صور "من غير ضرر":** الداتا مفيهاش سيارات سليمة، فالنوتبوك بيولّد صور اصطناعية. حط صور حقيقية في `app/test_images/no_damage/` لو عايز اختبار أصدق.
- **النشر على Hugging Face Spaces:** الدليل في `docs/HF_SPACES_DEPLOY.md`. **ما اتنشرش حاجة** وقرار النشر (حساب/token/عام أو خاص) ليك، وراجع رخصة الداتا قبل أي demo عام.

## قائمة بتحتاج مراجعة بشرية (مش بتتحل أوتوماتيك)

- **253 box خارج الصورة بأكتر من 5px** (في 249 صورة): الصور اتحجزت في `data_work/quarantine/manual_review_box/` مع overlays في `reports/review_overlays/`. لو راجعتها وصلّحتها، التغيير يتسجّل في `correction_log.csv` ويتعاد تشغيل 01.
- **16 JPEG تالفة:** في `quarantine/broken_jpeg/`. ممكن تتصلح بعد فحص بصري لو عايزهم.
- **الأزواج المتشابهة (158):** اتحكم عليها بالعين، وصورتين منها بدرجة تأكيد أقل (crop مقابل لقطة أوسع). القرارات في `borderline_overrides.csv`.
- **الـ 97 group المتكرر عبر train/val الأصليين:** اتحلّت بالـ split الجديد (مفيش group متقسّم).

## جدول الأعطال الشائعة

| العَرَض | الحل |
|---|---|
| `مفيش GPU!` | Runtime → Change runtime type → T4 GPU ثم Restart session |
| `CUDA out of memory` | `train_run` بينزل الـ batch تلقائيًا. لو لسه، قلّل `imgsz` أو `batch` يدويًا |
| Session انقطعت أثناء التدريب | الخلية الأولى ثم خلية Resume |
| `dataset.zip` مش موجود | شغّل نوتبوك 01 الأول |
| `models/best.pt` مش موجود | شغّل 03 الأول (أو التطبيق هيشتغل بالـ demo model) |
| 02B بيرفض تقييم test | الأوزان دي اتقيّمت قبل كده. اقرا `test_eval_done.json`؛ التخطي يحتاج `ALLOW_RERUN` وسبب |
| Drive بطيء | ما تقراش الصور من Drive أثناء التدريب؛ النوتبوكات بتنسخ لـ `/content` (القرص المحلي) |
