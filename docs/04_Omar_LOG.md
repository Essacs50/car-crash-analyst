# 04 — Saudi LOG: Application + Deployment

> العضو: **Saudi** (Member 4). الشرح بالعربي المصري، والمصطلحات التقنية / الكود / أسماء الملفات بالإنجليزي.
> اللوج ده اتكتب **أثناء الشغل**. أي رقم هنا إما رقم حقيقي من اختبار محلي (مكتوب جنبه "local sample test") أو `⏳` يعني لسه مستني تشغيل Colab. مفيش أي رقم متخمّن.
> ⚠️ كل الاختبارات المحلية اتعملت بالموديل الجاهز `yolo11n.pt` (COCO — 80 كلاس عادي زي person/car/bird). **الموديل ده مش متدرّب على أضرار العربيات**، يعني الـ boxes اللي طلعت في الاختبارات (toilet, knife, kite...) **مش** detections لأضرار. الاختبار كان على الـ plumbing (الأنابيب) والـ error handling مش على الدقة.

---

## 1. الهدف

أنا مسؤول عن **آخر حتة في المشروع**: اللي المستخدم بيشوفها فعلًا. لازم أحوّل `best.pt` (اللي Omar هيدرّبه) لتطبيق ويب بسيط:
المستخدم يرفع صورة عربية → الموديل يلاقي أماكن الضرر → التطبيق يرسم box + اسم الكلاس + الـ confidence، ويعرض جدول بالنتايج وعدد كل كلاس، ومعاه slider للـ confidence، ويقول الاستنتاج أخد كام ms.

ليه مهم: من غير التطبيق مفيش حد (مشرف / عميل) يقدر "يجرّب" الموديل. ومن غير error handling محترم أي ملف غلط (PDF، صورة بايظة، صورة ضخمة) هيوقّع التطبيق قدام الناس.

الاعتماد: **مفيش** — بنيت كل حاجة بـ `yolo11n.pt` الجاهز، والتبديل لـ `models/best.pt` أوتوماتيك لما الملف يظهر.

## 2. المدخلات

| من | إيه | ملاحظة |
|---|---|---|
| Coordinator | `config.yaml`, `src/common.py` (`load_config`, `set_seed`, `print_env`), `src/logger.py` (`log_result`), `docs/_team_brief.md` | استخدمتهم زي ما هم. **ما عدّلتش ولا ضفت مفاتيح** في `config.yaml`. |
| Omar (لسه) | `models/best.pt` + قيمة الـ `imgsz` اللي اتدرّب بيها | ⏳ لسه ماوصلش. الـ app بيشتغل بـ fallback لحد ما يوصل. |
| Hady (جزئيًا، قراءة فقط) | `_local/dataset/images/test` + labels (عينة محلية) | notebook 04 بيقرا منها لو موجودة (اتلاقت محليًا) — ما بعدّلش فيها. |
| الداتا الأصلية (read-only) | `archive/validation/validation/*.jpg` + `0Val_via_annos.json` | استخدمتهم في الاختبار السريع وفي fallback للـ notebook. ما اتعدّلش فيها حاجة. |
| إنترنت | `yolo11n.pt` اتحمّل من ultralytics (5.4 MB) | **نجح** التحميل. اتحط في `_local/models/yolo11n.pt`. |

---

## 3. التاسكات

### Task 1 — `app/inference.py` (المنطق كله من غير UI)

**عملت إيه:** ملف فيه كل المنطق القابل للاختبار من غير ما أشغّل Gradio: تحديد مكان الـ weights، تحميل الموديل (cached)، التحقق من الصورة، الـ predict، تحويل النتيجة لجداول، قياس الزمن، benchmark، warm-up.

**ليه:** لو المنطق جوه callbacks بتاعة Gradio مش هقدر أعمل unit test ولا أستخدمه في notebook. وكمان الفصل بيخلّي نفس الكود يشتغل في Colab و HF Spaces و الاختبار. من غيره أي bug في الـ UI يبقى صعب أعرف مصدره.

**عملته إزاي:**
- `resolve_model_path()` بترجّع `ModelSpec(path, is_demo, source, warnings)`. الترتيب: (1) env var `CAR_DAMAGE_MODEL` (2) `model_path` في `app/app_config.json` (3) `best.pt` جنب `app.py` / `app/models/` / `<project>/models/` / مجلد إضافي (الـ notebook بيدّيها `cfg["paths"]["models"]`) (4) fallback `yolo11n.pt` و `is_demo=True`. لو path متحدد صراحة (1 أو 2) وملفه مش موجود → **مش fatal**: بيتسجل warning ويكمّل بحث.
- `load_model()` بيعمل cache بـ `dict` + `threading.Lock` (Gradio بيشغّل الـ callbacks في threads). لو path شكله ملف وغير موجود → `ModelNotFoundError`. لو الملف تالف / مش checkpoint → `ModelLoadError` برسالة مفهومة.
- `model_class_names(model)` بتاخد الأسماء من `model.names` — **مفيش أسماء كلاسات hard-coded في التطبيق**، فلما `best.pt` يتحط هتظهر الـ 7 كلاسات لوحدها.
- `load_image()` بتقبل path / PIL / numpy / bytes وبترجّع `RGB PIL` + ملاحظات (انظر Task 3).
- `analyze_image()` بترجّع `AnalysisResult` ولا بترمي exception لأخطاء المستخدم؛ بترجّع `ok=False` و `error` برسالة جاهزة للعرض.
- `results_to_tables()` بتعمل جدولين: per-detection (`#, class, confidence, x1,y1,x2,y2, width_px, height_px, area_%_of_image`) ومعاه count per class (`class, count, mean_conf, max_conf`).
- `benchmark_model()`, `warmup()`, `device_label()`, `pick_device()` (cuda لو متاح وإلا cpu).

كود مختصر (الـ predict):
```python
results = model.predict(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]),   # ultralytics بتتوقع BGR للـ numpy
                        conf=conf, iou=iou, imgsz=imgsz, device=dev, verbose=False)
annotated = Image.fromarray(results[0].plot()[:, :, ::-1])                 # plot() بترجّع BGR -> نرجّعها RGB
```

**القرارات:**
| قرار | القيمة | بدائل | ليه |
|---|---|---|---|
| `conf` الافتراضي | 0.25 | 0.5 / 0.1 | هو default بتاع ultralytics في الـ predict. توازن معقول. **تخمين غير مضبوط** — لازم يتظبط بعد ما يبقى عندنا الموديل الحقيقي ومنحنى Precision/Recall من Essa. |
| `iou` (NMS) الافتراضي | 0.45 | 0.7 (default ultralytics) | أضرار قريبة من بعض (خدوش متجاورة) — 0.45 بيقلل الـ boxes المكررة. **تخمين**، قابل للتغيير من الـ Advanced accordion أو `app_config.json`. |
| `imgsz` | 640 | 1024 | نفس baseline بتاع Omar (yolo11s, 640). **لو Omar غيّر imgsz للأفضل لازم نغيّره في `app_config.json`** (مفتوح تحت). |
| حد الحجم | 25 MB ملف / 100 MP / ضلع أقصى 2048 بعد التصغير / أقل ضلع 32px | — | أرقام اخترتها أنا (مش من الـ spec) لحماية الـ RAM على Spaces (16 GB). |
| CPU/GPU | auto | — | نفس الكود على Colab GPU و Spaces CPU. |

**النتيجة (local sample test):** الدوال اتختبرت في `app/test_app.py` — **17/17 passed** (التفاصيل في Task 7).

**مشاكل قابلتني:**
1. أول ما كتبت `test_resolve_falls_back_to_demo` فشل: assert على إن مفيش `best.pt`، بس تست تاني قبله (`test_resolve_env_var...`) كان بيكتب `best.pt` وهمي في نفس الـ temp dir → تلوّث بين الاختبارات. **الحل:** مجلد فاضي مخصوص للتست ده (`empty_dir`).
2. الاختبار بتاع "صورة 12000x9000" طلّع `DecompressionBombWarning` من PIL وكان بيفك الصورة كلها قبل ما أرفضها. **الحل:** قراءة `img.size` (من الـ header بس) والرفض قبل `img.load()` + كتم الـ warning لأن الحد بتاعنا (100 MP). ده بيمنع صورة ضخمة تاكل الـ RAM.

---

### Task 2 — `app/app.py` (واجهة Gradio)

**عملت إيه:** UI فيه: رفع صورة، slider للـ confidence، accordion "Advanced" فيه IoU slider و dropdown للـ imgsz، زرار Analyze، صورة النتيجة، سطر status (بانر + ملخص + الزمن)، جدول الـ detections، جدول عدّ الكلاسات. `main()` بـ `--share / --port / --model`.

**ليه:** ده المطلوب (upload → inference → boxes → جدول → slider). وبيشتغل على Colab بـ `--share` / `share=True`، وعلى HF Spaces كـ `app.py` من غير تعديل.

**عملته إزاي:**
- `run_inference()` هو الـ callback: بينادي `inf.analyze_image` وبيرجّع `(annotated, status_md, detections_df, counts_df)`.
- البانر: لو `spec.is_demo` → `> **WARNING - DEMO MODEL - not trained on car damage...**` ظاهر فوق التطبيق وفي كل نتيجة. وبيتجدد عند فتح الصفحة (`demo.load`) فلو حطيت `best.pt` يتلقط من غير restart للنتايج الجديدة.
- `demo.queue(max_size=16)` عشان requests كتير ما توقعش السيرفر.
- `inf.warmup()` قبل `launch()`.
- الـ API endpoint اسمه `/predict` (`api_name="predict"`) — استخدمته في `gradio_client` لاختبار السيرفر.
- ما استخدمتش `theme=` / `css=` عن قصد: في Gradio 6 اتنقلوا من `Blocks()` لـ `launch()` وده كان هيكسر التوافق مع إصدارات Gradio تانية على Spaces.

**القرارات:**
- **`gr.File` بدل `gr.Image` للرفع** (ده تغيير حصل بعد مشكلة، تحت). مع `on_upload` بيعرض معاينة للصورة فور رفعها أو رسالة الخطأ.
- صورة النتيجة `format="jpeg"` (أسرع من PNG).
- `show_error=True` في `launch`.

**النتيجة (local sample test):** السيرفر اشتغل فعلًا وتم استدعاؤه بـ `gradio_client` (التفاصيل في Task 7).

**مشاكل قابلتني (كلها اتصلّحت):**
1. **`gr.Image` بيرفض الملفات الغلط برسالة Gradio عامة.** جرّبت أرفع `notes.txt` و `bad.jpg` (JPEG مزيّف) عن طريق الـ client — الـ component نفسه رمى `Could not preprocess input component ... Expected a ImageData` **قبل** ما الكود بتاعي يتنفّذ، فالمستخدم كان هيشوف "Error" عامة بدل رسالة مفهومة. **الحل:** غيّرت الرفع لـ `gr.File` (من غير تقييد types) ورسالة الخطأ بقت من `inference.load_image`. اتأكدت بعد التغيير: `.txt` → `Unsupported file type '.txt'...` و `bad.jpg` → `corrupted or not a real image`.
2. **SyntaxError** في `app.py` (f-string انكسرت على سطرين) — السبب إني عدّلت الملف بسكريبت patch والـ `\n` اتحوّلت لسطر فعلي. اتلقط أول ما شغّلت السيرفر والـ monitor قال إن العملية خرجت بـ exit code 1. اتصلّح بـ Edit.
3. **السيرفر القديم فضل شغال على نفس الـ port** (7871) من محاولة أولى (`nohup` اللي ماكانش بيكتب log) — محاولتي التانية فشلت بـ `Cannot find empty port in range: 7871-7871` وطلبات الـ client كانت بتروح للسيرفر القديم. **الحل:** لقيت الـ PID بـ `Get-NetTCPConnection` وقفلته، وبقيت أشغّل السيرفر بـ `run_in_background` ببورت منفصل وأقفله بعد الاختبار (اتأكدت إن مفيش حاجة سامعة على 7860/7871/7872 في الآخر).
4. **سكريبت الاختبار الأول** مرّر path بصيغة Git-Bash (`/c/Users/...`) لـ Python على Windows → `File ... does not exist` — ده كان غلطي في الاختبار مش في التطبيق. اتصلّح بـ `C:/...`.
5. **أول طلب بطيء جدًا:** أول استدعاء عبر الـ client رجّع "Inference time: 71057 ms" (والـ breakdown بتاع ultralytics كان بيقول model 6600 ms بس). التفسير: أول predict بيبني الـ predictor ويعمل setup + الجهاز كان مشغول بعمليات تانية (فريق شغال بالتوازي). **الحل:** `inf.warmup()` قبل ما السيرفر يفتح (اتأكدت من ظهور `warm-up OK` في الـ log). بعد الـ warm-up أول طلب فعلي اتحسب 260–545 ms inference. الـ 71 ثانية دي ما كررتهاش ولا حلّلتها أكتر — سجّلتها كحقيقة ملاحَظة.
6. **الـ round-trip أطول من زمن الاستنتاج:** من الـ client الوقت الكلي كان ~5.1–6.6 s (قبل ما أغيّر صورة النتيجة لـ jpeg) و ~3.5–3.9 s بعد التغيير، بينما الاستنتاج نفسه 170–420 ms. يعني أغلب الوقت في نقل الصور/Gradio على الجهاز ده (وهو مزحوم). **ما عملتش profiling**، فالسبب الدقيق تخمين؛ لكن فرق الـ jpeg مقاس فعلًا. عشان كده الـ UI بيعرض "Inference time" (الموديل) مش وقت الصفحة كله.
7. **ما قدرتش أفتح الـ UI في متصفح** (الـ Browser pane رفض الـ navigation لـ 127.0.0.1) فالـ layout البصري **ما اتشافش بالعين**؛ اللي اتأكد منه هو الـ API والـ config والـ callbacks عبر `gradio_client`. محتاج حد يفتح الرابط ويتأكد من الشكل.

---

### Task 3 — Error handling

**عملت إيه:** كل حالة من المطلوبة بتديّ رسالة واضحة بدل stack trace:

| الحالة | الرسالة (مختصرة) | فين |
|---|---|---|
| نوع ملف غلط (.txt/.pdf...) | `Unsupported file type '.txt'. Please upload one of: .jpg, .jpeg, .png, .bmp, .webp.` | `load_image` |
| صورة بايظة / مقطوعة / مش صورة | `The file could not be read as an image - it is corrupted...` | `Image.verify()` + try/except |
| ملف فاضي (0 bytes) / مش موجود / مفيش صورة | `The file is empty` / `File not found` / `No image was provided` | `load_image` |
| ملف أكبر من 25 MB | `File is too large (x MB)...` | قبل الفك |
| أكتر من 100 MP | `Image is too large (...)` | قبل فك البكسلات (header بس) |
| ضلع طويل > 2048px | **بيتصغّر أوتوماتيك** + ملاحظة في الـ UI: `Large image (5000x3000) was downscaled to 2048x1229...` | `load_image` |
| صغيرة جدًا (< 32px) | `Image is too small` | `load_image` |
| مفيش detections | `No damage detected at confidence >= 0.25. (Try lowering...)` (مع الـ demo model: `No objects detected ... (demo model)`) | `analyze_image` |
| ملف الموديل مش موجود | `Model file not found: ...` | `load_model` |
| weights بايظة | `Could not load the model '...': ...` | `load_model` |
| CUDA OOM وقت الاستنتاج | رسالة + اقتراح تقليل imgsz | `analyze_image` |
| إعدادات غلط (conf خارج 0..1) | `Confidence threshold must be between 0 and 1.` | `_validate_params` |

**ليه:** المستخدم الحقيقي بيرفع أي حاجة. من غير ده: stack trace أو تطبيق واقف، أو أسوأ — صورة ضخمة بتاكل الـ RAM على Space مجاني. وكمان "no detections" لازم يتقال صراحة عشان ما يتفهمش إن التطبيق عَلِق.

**عملته إزاي:** exceptions مخصصة (`AppError` → `InvalidImageError`, `ModelNotFoundError`, `ModelLoadError`) رسايلها آمنة للعرض. `analyze_image` بتمسكهم وبترجّع `AnalysisResult(ok=False, error=...)`. استثناءات غير متوقعة وقت الـ predict بتتمسك وبتتحوّل لرسالة.

**القرارات:** الصورة الكبيرة **تتصغّر** (مش تترفض) لأن YOLO أصلًا بيعمل letterbox لـ imgsz (640)، فالتصغير لـ 2048 مش بيأثر على الدقة تقريبًا (لكن ممكن يأثر على الأضرار الصغيرة جدًا لو imgsz كبير — ملاحظة). الصورة المرفوضة هي اللي حجمها خطر (100 MP+).

**النتيجة (local sample test):** 12/12 error-path checks passed في notebook (جدول في Task 7)، و 17/17 unit tests. كمان اختبرت عن طريق السيرفر الحي: `.txt`، `bad.jpg`، `None`، و `conf=0.95` (→ "No objects detected").

**مشاكل:** مشكلة `gr.Image` فوق (Task 2 #1) هي الوحيدة المهمة. ملحوظة: JPEG مقطوع (أول ثلث الملف) اتعامل معاه صح كـ corrupted (`OSError`) مش crash — اتسجّل في الاختبار.

---

### Task 4 — قياس زمن الاستنتاج

**عملت إيه:** (أ) كل نتيجة بتعرض `inference_ms` (وقت `model.predict` الفعلي بـ `time.perf_counter`) + تفصيل ultralytics (preprocess / model / postprocess+NMS). (ب) `benchmark_model()` للـ benchmark.

**ليه:** السرعة جزء من جودة التطبيق، والسؤال "هل يصلح real-time؟" لازم يتجاوب برقم.

**عملته إزاي:** warm-up (أول 2 نداء بيتشالوا — CUDA init و cuDNN autotune بيخلّوا أول نداءات أبطأ)، بعدين `repeats` مرات على كل صورة، وعلى GPU بنعمل `torch.cuda.synchronize()` قبل وبعد القياس (لأن CUDA غير متزامن ومن غيره بنقيس وقت الإطلاق مش وقت التنفيذ). بيطلّع mean / median / p95 / min / max / fps.

**النتيجة — local sample test (21 صورة في الـ suite، benchmark على 5 صور × 3 مرات، `yolo11n.pt`, imgsz=640, بعد 2 warm-up):**

| device | mean ms | median | p95 | min | max | fps | hardware |
|---|---:|---:|---:|---:|---:|---:|---|
| cpu | 217.0 | 214.1 | 288.1 | 162.6 | 302.8 | 4.61 | CPU (12 logical cores) |

⚠️ الجهاز كان مشغول بعمليات فريق تانية بالتوازي، والموديل nano مش الـ `yolo11s` النهائي، فالرقم ده **مش** رقم المشروع النهائي. (نفس اختبارات الوحدة سجّلت 173–193 ms للصور الـ 3 — تفاوت طبيعي.)
**GPU (T4) و CPU مع `best.pt` الحقيقي:** `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab` (`reports/csv/app_benchmark.csv`). مفيش GPU على الجهاز ده (`torch 2.15.0+cpu`)، النوتبوك بيطبع رسالة وبيتخطى صف الـ GPU.

---

### Task 5 — `app/requirements.txt` + `docs/HF_SPACES_DEPLOY.md`

**عملت إيه:** requirements مناسب لـ CPU Space + دليل نشر خطوة بخطوة. **ما نشرتش أي حاجة.**

**ليه:** HF Spaces مش بتعرف إيه المطلوب غير من `requirements.txt`. وCPU-only torch أصغر وأسرع في الـ build.

**القرارات:**
- `--extra-index-url https://download.pytorch.org/whl/cpu` + `torch>=2.2.0`, `torchvision>=0.17.0`, `ultralytics>=8.3.0`, `opencv-python-headless>=4.8.0` (headless عشان `libGL` مش موجودة على Spaces), `pillow`, `numpy>=1.24,<3`, `pandas`, `pyyaml`.
- **`gradio` مش في الملف** عن قصد: Space بيثبّت Gradio حسب `sdk_version` في header الـ README؛ لو ضفناه ممكن يتعارض. للتشغيل المحلي الدليل بيقول `pip install -r app/requirements.txt "gradio>=5.0"`.
- **على Colab ما تعملش `pip install -r` للملف ده** (CPU torch هيستبدل الـ GPU torch بتاع Colab) — النوتبوك بيعمل `pip install ultralytics gradio` بس.
- الـ lower-bounds اخترتها بناءً على النسخ المركّبة عندي (ultralytics 8.4.218 / gradio 6.32.0 / torch 2.15) ومتحدّدة بشكل متحفّظ — **ما جرّبتش build حقيقي على Spaces**، فالدليل نفسه بيقول كده وفيه جدول troubleshooting.

**النتيجة:** الملفين اتكتبوا. `HF_SPACES_DEPLOY.md` فيه: التحضير، إنشاء Space، شكل الـ repo (flatten لـ `app.py` في الـ root)، header الـ README (`sdk: gradio`, `sdk_version: 6.32.0`, `app_file: app.py`)، الدفع بـ git + LFS أو `hf upload`، مراقبة الـ build، checklist بعد النشر، troubleshooting، تحديث الموديل، وبديل (weights في model repo — **مش مطبّق**).

**مشاكل:** ما اتحققتش من أمر الـ CLI الحالي لـ huggingface_hub (الاسم اتغيّر بين الإصدارات) فكتبت ده صراحة في الدليل. تفاصيل Spaces اللي من ذاكرتي (hardware specs, sleeping) مكتوبة بصيغة "راجع وثائق HF" ومش مضمونة.

---

### Task 6 — `notebooks/04_Saudi_App.ipynb`

**عملت إيه:** notebook رفيع بيتبع cell-1 pattern، متولّد بـ nbformat من `notebooks/_build_04_saudi_app.py` (ما اتكتبش يدويًا).

**الخلايا بالترتيب:** (1) setup: Colab? mount Drive + `pip install ultralytics gradio` / محليًا يلاقي `config.yaml`؛ `sys.path` لـ `src` و `app`؛ `load_config()`, `set_seed(42)`, `print_env()`, `logger.configure` (2) تحميل الموديل + `log_result` (3) فحص على صورة (4) تشغيل Gradio (`prevent_thread_lock=True`، `share=IN_COLAB`) (4b) نداء السيرفر بـ `gradio_client` + اختبار ملف غلط (5) benchmark CPU و GPU لو متاح → `reports/csv/app_benchmark.csv` (6) الـ test suite → `reports/csv/app_tests.csv` + `reports/charts/app_tests/<category>/*.jpg` + `contact_sheet.jpg` (7) إغلاق السيرفر محليًا / ترك الرابط شغال على Colab.

**القرارات:**
- `LAUNCH_SHARE = IN_COLAB` و `KEEP_DEMO_ALIVE = IN_COLAB` — flags بتخلي النوتبوك يشتغل محليًا من غير blocking أو link عام.
- `logger.configure(cfg, sample_n=0)` في الأول وبعدين `sample_n = عدد الصور الفعلي` — عشان الـ label في اللوج يبقى "local sample test (21 images)" وليس 200 (قيمة config العامة) اللي مش بتخص اختباري.
- الـ test suite (في `app/test_suite.py`، مش في النوتبوك): 
  - **unseen**: الـ test split المجمّد لو `dataset/images/test` موجود (Colab)، وإلا الـ validation الأصلي (قراءة فقط) — ومكتوب في عمود `source` إنها مش مضمونة unseen، لأن الـ validation الأصلي بيتدمج في الـ pool وبيتقسم من جديد.
  - **multi_damage**: صور الـ ground truth بتاعتها فيها ≥ 2 كلاسات مختلفة (من labels أو من `0Val_via_annos.json`).
  - **no_damage**: **مصنّعة** (أبيض، منظر طبيعي مرسوم بـ PIL، noise، مربعات ملونة) لأن مفيش صور عربيات سليمة في الداتا. **حد محتاج يحط صور عربيات سليمة حقيقية في `app/test_images/no_damage/`** وهتتضاف تلقائيًا.
  - **low_quality**: من أول صورتين unseen: `dark` (سطوع 0.18)، `very_dark` (0.06)، `blurred`، `tiny_heavy_jpeg` (تصغير 8× + JPEG quality 8)، `noisy` (gaussian σ=45). وبيتسجل `n_det_on_original` للمقارنة.
  - **error_paths**: 12 حالة.

**النتيجة:** شغّلت النوتبوك end-to-end محليًا بـ `jupyter nbconvert --execute` — **خلص من غير errors**.

**مشاكل:** مفيش errors وقت التنفيذ. ملاحظة: محليًا لقى الـ notebook `_local/dataset/images/test` (عينة Hady المحلية) فاستخدمها كـ "frozen test split" (هي عينة صغيرة مش الـ split الكامل).

---

### Task 7 — الاختبار المحلي (النتايج الفعلية — local sample test)

كلها بـ `yolo11n.pt` (demo model). الجهاز: Windows 11، Python 3.13.1، ultralytics 8.4.218، gradio 6.32.0، torch 2.15.0+cpu، **من غير GPU**.

**1) تحميل الموديل:** `yolo11n.pt` اتحمّل من ultralytics بنجاح (5.4 MB). ✅

**2) `python app/test_app.py` — 17/17 passed.** بيغطي: fallback للـ demo، env var صح وغلط، ملف موديل مش موجود، weights بايظة، **3 صور حقيقية**، أسماء الكلاسات من الموديل (80، `names[2]=='car'`)، نوع ملف غلط (.txt/.pdf)، صورة بايظة / JPEG مقطوع / ملف فاضي، لا صورة / ملف مش موجود، صورة 5000×3000 تتصغّر لـ 2048، 108 MP تترفض، ملف > 25 MB يترفض، صورة 10×10 تترفض، no detections، RGBA/L/P modes، إعدادات غلط، رفع الـ threshold ما بيزودش الـ boxes، benchmark.
   الـ 3 صور الحقيقية (من `archive/validation/validation`): `bird×1 (178 ms)`, `bench×1 (173 ms)`, `truck×2 (193 ms)` — كلام عن COCO classes طبعًا، مش أضرار.

**3) تشغيل التطبيق فعلًا وضربه بـ `gradio_client`** (`python app/app.py --port 7872` بـ `CAR_DAMAGE_MODEL` على yolo11n.pt، بعد ما اتأكد `warm-up OK` و `Running on local URL`):
   - صورة صحيحة ×3 (قبل + بعد التعديلات) → رجّع صورة annotated + status + جدولين. مثال: `2 detection(s): truck x2`, `Inference time: 172–545 ms on CPU (preprocess 8–24 / model 129–448 / postprocess+NMS 4–29 ms) - image 1632x1224px`. ✅
   - `.txt` → `Error: Unsupported file type '.txt'...` ✅
   - JPEG مزيّف → `...corrupted or not a real image (OSError).` ✅
   - `None` → `Error: No image was provided...` ✅
   - `conf=0.95` → `No objects detected at confidence >= 0.95 (demo model).` ✅
   - بانر الـ demo ظاهر في كل رد. ✅
   - بعد كده السيرفر اتقفل (مفيش أي process سامع على 7860/7871/7872).

**4) النوتبوك end-to-end (`jupyter nbconvert --execute`, محليًا)** — نجح. الناتج:
   - `reports/csv/app_benchmark.csv`, `reports/csv/app_tests.csv`, `reports/charts/app_tests/...` (21 صورة annotated + `contact_sheet.jpg`) — في `_local/reports/` (config local).
   - ملخص الـ test suite (21 صورة، demo model — **مش دقة**):

| category | images | with_detections | mean_boxes | mean_ms |
|---|---:|---:|---:|---:|
| unseen | 4 | 3 | 1.0 | 276.7 |
| multi_damage | 3 | 1 | 0.3 | 213.5 |
| no_damage | 4 | 1 | 0.5 | 252.9 |
| low_quality | 10 | 2 | 0.2 | 175.8 |

   - **تحذير في تفسيرها:** "with_detections" مع `yolo11n` معناها "لقى أي كائن COCO"، مش ضرر. أمثلة: صورة unseen اتصنّفت `knife,toilet`، وصورة no_damage (المنظر الطبيعي المرسوم) اتصنّفت `kite, sports ball` بـ 0.711 (false alarm للموديل الجاهز). الصور الـ dark/very_dark/blurred/tiny_jpeg كلها رجّعت 0 detection بعد ما الأصل كان فيه 2 و 1 — بينما `noisy` طلّع `tie` و `person` (false positives بسبب الـ noise). **ده مجرد سلوك الموديل الجاهز؛ سلوك `best.pt` الحقيقي ⏳.**
   - **error_paths: 12/12 PASS.**
   - اللوج الأوتوماتيك بتاع النوتبوك اتكتب في `_local/docs/04_Saudi_LOG.md` (مش هنا) — زي ما الـ brief قال.

---

### Task 8 — `README.md` للمشروع

**عملت إيه:** `README.md` في الـ root: إيه المشروع، architecture، folder tree، quick start على Colab بالترتيب، جدول نتايج بـ `⏳`، limitations، ملاحظات صريحة.

**ليه:** أول حاجة أي حد بيفتح المشروع.

**القرارات:** كتبت إن "مفيش تدريب كامل اتشغّل" بوضوح في أول الملف، وإن الأرقام كلها placeholder. جدول الـ tree فيه ملفات أعضاء تانيين (مكتوب إنها بتتعمل لما يسلّموا). ما حطيتش أي رقم نتيجة.

**مشاكل:** مفيش. (لازم الـ Coordinator يراجع جدول الـ tree مع الملفات الفعلية لما الباقي يخلص.)

---

## 4. الملفات اللي طلّعتها

| الملف | فيه إيه |
|---|---|
| `app/inference.py` | كل منطق الاستنتاج (بدون UI) |
| `app/app.py` | واجهة Gradio + CLI |
| `app/test_app.py` | 17 unit test لـ inference |
| `app/test_suite.py` | الـ test suite النهائي (categories + degrade + error paths + contact sheet) |
| `app/requirements.txt` | dependencies لـ HF Spaces (CPU) |
| `notebooks/04_Saudi_App.ipynb` | النوتبوك (متولّد) |
| `notebooks/_build_04_saudi_app.py` | generator النوتبوك بـ nbformat |
| `docs/HF_SPACES_DEPLOY.md` | دليل النشر (مفيش نشر اتعمل) |
| `docs/04_Saudi_LOG.md` | اللوج ده |
| `README.md` | README المشروع |
| `_local/models/yolo11n.pt` | الموديل الجاهز (محلي فقط، مش للتسليم) |
| ناتج التشغيل المحلي (محلي فقط): `_local/reports/csv/app_benchmark.csv`, `app_tests.csv`, `_local/reports/charts/app_tests/**`, `_local/docs/04_Saudi_LOG.md` | نتايج العينة |
| **على Colab هتتولّد:** `reports/csv/app_benchmark.csv`, `reports/csv/app_tests.csv`, `reports/charts/app_tests/**` | ⏳ |
| اختياري (مش مكتوب): `app/app_config.json` (`model_path/conf/iou/imgsz`) و `app/test_images/no_damage/*` | |

## 5. إزاي تعيد الشغل من الأول على Colab

1. ارفع `car_damage_project/` على `MyDrive/` (بعد ما Hady و Omar يخلّصوا، لازم `models/best.pt` يكون موجود؛ لو مش موجود التطبيق هيشتغل بالـ demo model وهيحذّر).
2. افتح `notebooks/04_Saudi_App.ipynb` في Colab → `Runtime → Change runtime type → T4 GPU` (عشان benchmark الـ GPU؛ من غيره بيشتغل على CPU).
3. شغّل الخلايا بالترتيب (أو Run all). الخلية الأولى هتعمل mount لـ Drive وتثبّت `ultralytics gradio`.
4. خلية Launch هتطبع `share url` (`https://....gradio.live`) — ده رابط الـ demo العام (شغال طول ما الـ session شغالة).
5. الـ benchmark والـ test suite هيتحفظوا في `reports/` على Drive وهيتضافوا للّوج (`log_result`) — عنوانهم `FULL RUN (Colab)`.
6. **لو `best.pt` من training بـ imgsz مختلف عن 640:** اعمل `app/app_config.json` فيه `{"imgsz": 1024}` قبل التشغيل.
7. لو الـ session فصلت: شغّل الخلايا من الأول (التطبيق stateless).
8. لتشغيل التطبيق لوحده: `python app/app.py --share`. للنشر: `docs/HF_SPACES_DEPLOY.md` (بعد موافقتك).

---

## 6. مفاهيم لازم تفهمها

**Gradio.** مكتبة Python بتبني واجهة ويب حوالين دالة: بتعرّف inputs (صورة، slider) و outputs (صورة، جدول) وبتربطهم بدالة `fn`. بتشغّل سيرفر محلي، ولو `share=True` بتعمل tunnel لرابط `*.gradio.live` عام مؤقت (أسبوع تقريبًا). على Colab ده المهم لأن مفيش IP عام. مثال: `btn.click(run_inference, [img, conf], [out_img, table])`. بيدّي كمان API تلقائي (`gradio_client`) استخدمته للاختبار.

**Inference.** استخدام الموديل المدرّب على صورة جديدة (من غير تعديل أوزان). الخطوات في YOLO: (1) preprocess: resize + letterbox لـ `imgsz` + normalize (2) forward pass → آلاف الـ candidate boxes كل واحد ليه (x,y,w,h) + score لكل كلاس (3) postprocess: فلترة بالـ confidence + NMS. ultralytics بترجّع الزمن بالـ ms لكل مرحلة (`result.speed`).

**NMS (Non-Maximum Suppression).** الموديل بيطلّع كذا box حوالين نفس الضرر. NMS بيرتّبهم بالـ confidence، ياخد الأعلى، يشيل أي box من نفس الكلاس بتتقاطع معاه أكتر من حد الـ IoU، ويكرر. مثال: 3 boxes على نفس الخدش (0.9, 0.8, 0.4) بـ IoU بينهم 0.7 → يفضل الـ 0.9 بس.

**Confidence threshold vs IoU threshold.** مختلفين تمامًا:
- **confidence**: "قد إيه الموديل متأكد؟" — أي box أقل منه بيتشال. رفعه ← precision أعلى (false alarms أقل) و recall أقل (بيفوّت أضرار). نزوله العكس.
- **IoU (NMS)**: "الـ boxes المتداخلة تتشال إمتى؟" — لو واطي (0.3) بيشيل كتير ممكن يمسح ضررين قريبين من بعض؛ لو عالي (0.9) بيسيب boxes مكررة.
مثال: slider الـ confidence على 0.25 ممكن يطلّع 8 boxes؛ على 0.6 ممكن 3. أما IoU فبيغيّر "مكرر ولا لا" مش "متأكد ولا لا". (وللمعلومية: وقت حساب mAP بتستخدم conf واطي جدًا 0.001 عشان تشوف منحنى PR كامل؛ للعرض بنستخدم 0.25.)

**ليه الموديل الجاهز مجرد placeholder.** `yolo11n.pt` اتدرّب على COCO (80 كلاس عادي: person, car, bird, toilet...). مفيش فيه كلاس "dent" ولا "scratch"، وبيشوف "toilet" في صورة عربية. يعني مفيد بس عشان نتأكد إن الكود (رفع، رسم، جدول، زمن، errors) شغال — ملوش أي قيمة كنتيجة. عشان كده فيه بانر تحذير بيظهر لما `best.pt` مش موجود.

**Latency vs Throughput.** latency = وقت صورة واحدة (ms) — اللي المستخدم بيحسه. throughput = كام صورة في الثانية (FPS) — مهم لو فيه ضغط/فيديو. `fps = 1000 / mean_ms` لطلب واحد في المرة (217 ms ← 4.6 fps). الـ batching بيزوّد throughput على GPU لكن مش بيقلّل latency الصورة الواحدة. وبنشيل أول نداءين (warm-up) لأن التهيئة بتضخّم أول نداء.

**HF Spaces basics.** مضيّف مجاني لتطبيقات ML: Space = git repo؛ بتحط `app.py` + `requirements.txt` + README بـ header (`sdk: gradio`, `sdk_version`, `app_file`)، وأي push بيعمل rebuild. الملفات الكبيرة (`best.pt`) لازم Git LFS. الهاردوير المجاني CPU. تفاصيل خطوة بخطوة في `docs/HF_SPACES_DEPLOY.md`.

**ليه error handling.** (1) أمان/استقرار: ملف ضخم أو "decompression bomb" ممكن يوقّع Space ذاكرته محدودة. (2) تجربة مستخدم: رسالة "الملف مش صورة" أحسن من stack trace. (3) صدق: "No damage detected" لازم تتقال صراحة. (4) الاختبارات: كل حالة ليها test. المبدأ: **أخطاء المستخدم = رسالة، أخطاء البرنامج = log**.

**أنواع الـ resize/letterbox.** YOLO بيصغّر الصورة مع الحفاظ على النسبة ويضيف padding لـ `imgsz×imgsz` (letterbox). عشان كده الإحداثيات اللي بنعرضها بترجع على إحداثيات الصورة الأصلية (ultralytics بتعملها). وده السبب إن تصغير صورة 5000px لـ 2048 قبل الاستنتاج مش بيغيّر الكثير.

**BGR vs RGB.** OpenCV/ultralytics بيشتغلوا بـ BGR على numpy؛ PIL و Gradio بـ RGB. غلطة القنوات بتغيّر الألوان وبتقلل الدقة من غير error — عشان كده في الكود `[:, :, ::-1]` مرتين (دخول وخروج).

**EXIF orientation.** صور الموبايل بتتخزن مقلوبة مع flag دوران؛ `ImageOps.exif_transpose` بتصلّحها، وإلا الموديل هيشوف العربية على جنبها.

---

## 7. أسئلة متوقعة في المناقشة + إجاباتها

1. **ليه Gradio مش Streamlit / Flask؟** Gradio مصمم لـ demos بتاعة ML: بيدّي رفع صور وعرض صور وجداول وslider في كم سطر، بيشتغل في Colab بـ `share=True` من غير سيرفر، وHF Spaces بتدعمه أصلًا. Flask هيحتاج HTML/JS يدوي؛ Streamlit ممكن لكن Gradio أبسط للـ Colab.

2. **التطبيق بيستخدم أنهي موديل؟** `models/best.pt` (اللي Omar يختاره بناءً على val metrics). لو مش موجود بيرجع لـ `yolo11n.pt` وبيظهر تحذير واضح إنه demo. وأنا نفسي ما اختبرتش الدقة بالموديل الحقيقي لسه (⏳).

3. **إيه الفرق بين confidence و IoU threshold، وليه الاتنين عندك؟** (شرحتهم فوق) الـ confidence بيحدد "نصدّق الـ box ولا لا"، والـ IoU بتاع NMS بيحدد "boxes متداخلة تتدمج ولا لا". الاتنين بيأثروا على عدد الأضرار اللي المستخدم بيشوفها، فاديته الاتنين، والـ IoU مخبّي في Advanced.

4. **ليه 0.25 و 0.45؟** قيم افتراضية معقولة (0.25 هو default ultralytics للـ predict). **مش مضبوطة** على بيانات المشروع. الخطوة الصح بعد الموديل الحقيقي: نشوف منحنى Precision-Confidence / F1-Confidence من Essa ونختار threshold بيعظّم F1 أو يخدم سيناريو الاستخدام (تأمين: نفضّل recall أعلى؟).

5. **لو الصورة مفيهاش ضرر؟** بيطلع "No damage detected at confidence ≥ x". ملاحظة مهمة: ده معناه "مفيش حاجة فوق الـ threshold" مش "العربية سليمة 100%". واختبار no-damage عندي محلي بصور مصنّعة (مش عربيات سليمة حقيقية) فلازم نضيف صور حقيقية.

6. **إزاي بتتعامل مع الصور الضخمة أو الملفات الغلط؟** حدود: 25 MB للملف، 100 MP (بنتحقق من الـ header قبل الفك)، الضلع الطويل بيتصغّر لـ 2048 مع رسالة، نوع الملف بيتحقق من الامتداد وبعدين `Image.verify()` للمحتوى، والـ exceptions بتتحول لرسايل. كل حالة ليها test (17 unit + 12 error-path).

7. **ازاي قست الزمن، وهل الرقم موثوق؟** `time.perf_counter` حوالين `model.predict` + `cuda.synchronize` على GPU + warm-up. الرقم المحلي (217 ms mean على CPU بـ yolo11n) **مش** رقم المشروع: موديل مختلف وجهاز مشغول. رقم T4 و CPU مع `best.pt` ⏳. وفرّقت بين زمن الاستنتاج وزمن الـ round-trip الكلي في Gradio (لاحظت 3.5–6 s على الجهاز المزحوم بسبب نقل الصور).

8. **ليه فصلت `inference.py` عن `app.py`؟** testability و reuse: نفس الدوال بتتستخدم في الـ unit tests و notebook و التطبيق، ومن غير ما أشغّل UI. ولو غيّرنا الـ UI (Streamlit مثلًا) المنطق يفضل.

9. **إيه اللي ممكن يغلط في النشر على Spaces؟** إصدار Gradio مش متطابق مع `sdk_version`، `best.pt` مش LFS، opencv غير headless، ذاكرة. الدليل فيه troubleshooting. وأنا **ما نشرتش ولا جرّبت build حقيقي**، فالدليل مبني على الاختبار المحلي والمعرفة العامة.

10. **ليه الموديل الجاهز ظهّر "toilet" و "knife" على صور عربيات؟** لأنه متدرّب على COCO ومفيهوش كلاسات أضرار. ده بالظبط سبب البانر. النتايج دي بتثبت إن الـ pipeline شغال، مش إن الموديل شغال.

11. **الخصوصية؟** الصور بتتعالج في الذاكرة/temp الخاصة بـ Gradio ومش بنخزّنها في كودنا، لكن Space عام = أي حد يقدر يرفع. لو الصور حساسة (لوحات سيارات، وجوه) لازم Space خاص وتنبيه للمستخدم. ما عملناش blurring للوحات.

---

## 8. حاجات لسه مفتوحة

- [ ] **`models/best.pt` الحقيقي** — لما Omar يسلّمه: شغّل notebook 04 على Colab (⏳ كل أرقام الـ benchmark و الـ test suite) وراجع صور `reports/charts/app_tests/` يدويًا.
- [ ] **`imgsz` النهائي** من Omar — لو مش 640 لازم `app/app_config.json`.
- [ ] **تظبيط `conf` و `iou`** بعد الموديل الحقيقي (الـ 0.25 / 0.45 تخمين).
- [ ] **صور عربيات سليمة حقيقية** في `app/test_images/no_damage/` — الـ no-damage الحالي مصنّع، ومحتاج نعرف false-alarm rate الحقيقي.
- [ ] **unseen الحقيقية على Colab** بتتاخد من `dataset/images/test` — لازم الـ dataset يكون فك على `/content/dataset` (notebook 03/02B هيكونوا عملوه؛ لو session جديدة لازم تفك `dataset.zip` الأول، وإلا الـ notebook هيرجع لـ `archive_dir` لو موجود). ⚠️ لو الاتنين مش موجودين هيقف بـ assertion واضح.
- [ ] **UI ما اتشافش بصريًا في متصفح** (الـ Browser pane رفض الاتصال) — لازم حد يفتح الرابط ويتأكد من الشكل (خصوصًا gr.File + المعاينة).
- [ ] **التحقق من اسم الكلاسات:** التطبيق مبيفرضش إن `best.pt` فيه 7 كلاسات المتفق عليها؛ لازم نتأكد بالعين من البانر / الجدول إنهم (`broken_lamp ... broken_glass`).
- [ ] **نشر HF Spaces** — **محتاج موافقتك الصريحة** (الدليل جاهز، ما نشرتش). وقرار public/private. وحساب HF + write token (مش عندي).
- [ ] **ترخيص الداتا/الموديل** لم يتراجع — لازم تتأكد قبل النشر العام.
- [ ] build حقيقي على Spaces لم يتجرّب: ممكن نحتاج نعدّل `sdk_version` أو الـ requirements.
- [ ] الـ round-trip البطيء (3.5–6 s) ما اتحلّلش؛ على Space/Colab ممكن يبقى أقل — يتقاس هناك.
- [ ] مفيش rate-limit / حماية من الإساءة في التطبيق (queue بس).
- [ ] عدد threads / الأداء على CPU Basic بتاع Spaces ما اتقاسش.


## تصحيح من المنسّق بعد التسليم (التحقق النهائي)
- **مشكلة:** `app/test_app.py::test_class_names_from_model` فشل (16/17) بعد ما Omar عمل smoke `best.pt` في `_local/models/`. الـ resolver بقى يلاقيه ويحمّله (7 كلاسات) بدل `yolo11n.pt` (80 كلاس)، والاختبار كان بيفترض الموديل الجاهز بس.
- **السبب:** افتراض في الاختبار مش bug في التطبيق (التطبيق عمل الصح: حمّل أحدث موديل متاح).
- **الحل:** الاختبار بقى يقبل الحالتين (COCO 80 كلاس أو موديل الضرر 7 كلاسات). النتيجة بعد التصحيح: 17/17 (محلي، CPU).


### 📊 نتيجة تلقائية — App - model loaded
> المصدر: **FULL RUN (Colab)** — 2026-12-02 23:54

- **weights**: /content/drive/MyDrive/car_damage_project/models/best.pt
- **found via**: found /content/drive/MyDrive/car_damage_project/models/best.pt
- **demo model (not trained on car damage)**: False
- **n classes**: 7
- **classes**: broken_lamp, missing_part, dent, torn, puncture, scratch, broken_glass


### 📊 نتيجة تلقائية — App - live server check
> المصدر: **FULL RUN (Colab)** — 2026-12-03 00:01

- **local_url**: http://127.0.0.1:7860/
- **share_url**: https://670879fd748cc0389a.gradio.live
- **valid image -> status**: **1 detection(s): broken_glass x1**
- **wrong file type -> message**: **Error: Unsupported file type '.txt'. Please upload one of: .jpg, .jpeg, .png, .bmp, .webp.**


### 📊 نتيجة تلقائية — App - inference time (model.predict, imgsz=640, first 2 calls discarded)
> المصدر: **FULL RUN (Colab)** — 2026-12-03 00:01

| device   |   imgsz |   n_images |   n_runs |   mean_ms |   median_ms |   p95_ms |   min_ms |   max_ms |   fps | hardware              |
|:---------|--------:|-----------:|---------:|----------:|------------:|---------:|---------:|---------:|------:|:----------------------|
| cpu      |     640 |          5 |       15 |     293.1 |         281 |    419.3 |    211.9 |    553.9 |  3.41 | CPU (2 logical cores) |

GPU row: not measured in this runtime.


### 📊 نتيجة تلقائية — App - final test suite per category (21 images)
> المصدر: **FULL RUN (Colab)** — 2026-12-03 00:01

| category     |   images |   with_detections |   mean_boxes |   mean_ms |
|:-------------|---------:|------------------:|-------------:|----------:|
| low_quality  |       10 |                 7 |          1   |     296.8 |
| multi_damage |        3 |                 2 |          2.3 |     340.8 |
| no_damage    |        4 |                 0 |          0   |     354   |
| unseen       |        4 |                 4 |          2   |     299.7 |


### 📊 نتيجة تلقائية — App - final test suite per image (csv: reports/csv/app_tests.csv)
> المصدر: **FULL RUN (Colab)** — 2026-12-03 00:01

| category     | image                                               | variant         |   gt_boxes |   n_det | pred_classes          |   max_conf |   n_det_on_original |   inference_ms | outcome                 |
|:-------------|:----------------------------------------------------|:----------------|-----------:|--------:|:----------------------|-----------:|--------------------:|---------------:|:------------------------|
| unseen       | 04022020_102617image958177.jpg                      | original        |          2 |       1 | broken_glass          |      0.937 |                 nan |          276.9 | detected something      |
| unseen       | 11112020_120632image229602.jpg                      | original        |          4 |       5 | puncture,scratch,torn |      0.746 |                 nan |          267.6 | detected something      |
| unseen       | 12102020_154149image229905.jpg                      | original        |          2 |       1 | missing_part          |      0.55  |                 nan |          244   | detected something      |
| unseen       | 15012020_145429image105951.jpg                      | original        |          1 |       1 | broken_glass          |      0.767 |                 nan |          410.2 | detected something      |
| multi_damage | 09122020_104607image95433.jpg                       | original        |          4 |       3 | puncture,scratch      |      0.421 |                 nan |          304   | detected something      |
| multi_damage | z2200923932046_db3a0c1135c4ed70f4a353ad3f3878ed.jpg | original        |          6 |       4 | scratch,torn          |      0.593 |                 nan |          355.5 | detected something      |
| multi_damage | Thumbnail15102020_150039image972570.jpg             | original        |          3 |       0 |                       |    nan     |                 nan |          362.8 | nothing above threshold |
| no_damage    | blank_white.png                                     | original        |        nan |       0 |                       |    nan     |                 nan |          359.9 | clean (no detections)   |
| no_damage    | landscape_synthetic.png                             | original        |        nan |       0 |                       |    nan     |                 nan |          336.3 | clean (no detections)   |
| no_damage    | random_noise.png                                    | original        |        nan |       0 |                       |    nan     |                 nan |          395.4 | clean (no detections)   |
| no_damage    | colored_boxes_synthetic.png                         | original        |        nan |       0 |                       |    nan     |                 nan |          324.2 | clean (no detections)   |
| low_quality  | 04022020_102617image958177.jpg                      | dark            |          2 |       1 | broken_glass          |      0.949 |                   1 |          378.1 | detected something      |
| low_quality  | 04022020_102617image958177.jpg                      | very_dark       |          2 |       1 | broken_glass          |      0.945 |                   1 |          322.3 | detected something      |
| low_quality  | 04022020_102617image958177.jpg                      | blurred         |          2 |       1 | broken_glass          |      0.914 |                   1 |          290.6 | detected something      |
| low_quality  | 04022020_102617image958177.jpg                      | tiny_heavy_jpeg |          2 |       1 | broken_glass          |      0.388 |                   1 |          293.9 | detected something      |
| low_quality  | 04022020_102617image958177.jpg                      | noisy           |          2 |       1 | broken_glass          |      0.942 |                   1 |          281.9 | detected something      |
| low_quality  | 11112020_120632image229602.jpg                      | dark            |          4 |       4 | puncture,torn         |      0.516 |                   5 |          264.7 | detected something      |
| low_quality  | 11112020_120632image229602.jpg                      | very_dark       |          4 |       0 |                       |    nan     |                   5 |          290.1 | nothing above threshold |
| low_quality  | 11112020_120632image229602.jpg                      | blurred         |          4 |       0 |                       |    nan     |                   5 |          279.2 | nothing above threshold |
| low_quality  | 11112020_120632image229602.jpg                      | tiny_heavy_jpeg |          4 |       0 |                       |    nan     |                   5 |          282.6 | nothing above threshold |
| low_quality  | 11112020_120632image229602.jpg                      | noisy           |          4 |       1 | broken_glass          |      0.811 |                   5 |          285   | detected something      |


### 📊 نتيجة تلقائية — App - error-path checks
> المصدر: **FULL RUN (Colab)** — 2026-12-03 00:01

| case                                   | got_ok   | message_shown_to_user                                                                                                                                                                                    | passed   |
|:---------------------------------------|:---------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------|
| wrong file type (.txt)                 | False    | Error: Unsupported file type '.txt'. Please upload one of: .jpg, .jpeg, .png, .bmp, .webp.                                                                                                               | True     |
| wrong file type (.pdf)                 | False    | Error: Unsupported file type '.pdf'. Please upload one of: .jpg, .jpeg, .png, .bmp, .webp.                                                                                                               | True     |
| corrupted image (.jpg with junk)       | False    | Error: The file could not be read as an image - it is corrupted or not a real image (OSError).                                                                                                           | True     |
| empty file                             | False    | Error: The file is empty (0 bytes).                                                                                                                                                                      | True     |
| no image uploaded                      | False    | Error: No image was provided. Please upload a car photo first.                                                                                                                                           | True     |
| file does not exist                    | False    | Error: File not found: ghost.jpg                                                                                                                                                                         | True     |
| image too small (10x10)                | False    | Error: Image is too small (10x10). Minimum side is 32px.                                                                                                                                                 | True     |
| too many pixels (108 MP)               | False    | Error: Image is too large (12000x9000 = 108 MP). Limit is 100 MP.                                                                                                                                        | True     |
| huge image 5000x3000 -> auto-downscale | True     | No damage detected at confidence >= 0.25. (Try lowering the threshold if you expect damage.) | Large image (5000x3000) was downscaled to 2048x1229 before inference (limit 2048px on the longer side).   | True     |
| blank image / no detections            | True     | No damage detected at confidence >= 0.90. (Try lowering the threshold if you expect damage.)                                                                                                             | True     |
| missing model file                     | False    | Error: Model file not found: /tmp/app_err_adhs8smb/no_such_dir/best.pt                                                                                                                                   | True     |
| corrupted model weights                | False    | Error: Could not load the model '/tmp/app_err_adhs8smb/corrupt.pt': TypeError: ERROR ❌️ /tmp/app_err_adhs8smb/corrupt.pt is not a loadable checkpoint — the file is empty, truncated or corrupted (Unpic | True     |
