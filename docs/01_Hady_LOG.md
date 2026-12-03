# 01 — Hady (Data Engineering) — Study Log

> اللوج ده مكتوب أثناء الشغل. الأرقام فيه 3 أنواع، ومتعلّمة بوضوح:
> - **`local sample test (200 images)`**: من تشغيل النوتبوك على عينة الـ 200 صورة (`_local/sample_archive`). حقيقية بس مش نتايج الداتا الكاملة.
> - **`full local annotation scan`**: فحص محلي حقيقي للداتا الأصلية كلها (13,945 صورة) بدون نسخ صور ولا export (`python -X utf8 src/full_scan.py`، النتايج في `_local/full_scan/`). ده مش تشغيل Colab، بس أرقامه حقيقية.
> - **`full local export`**: تشغيل حقيقي كامل محليًا على الداتا الكاملة **بعد الجولة التانية** (export فعلي + validation + zip في `_local/full_dataset_check/`، مش Colab). ده المرجع الحالي لأرقام الـ Final Dataset.
> - **`⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`**: أرقام التشغيل الكامل على Colab (النوتبوك بيضيفها تحت في الآخر عن طريق `log_result`). متكتبتش بإيدي.
>
> ملحوظة: `log_result` محليًا بتكتب في `_local/docs/01_Hady_LOG.md` (مش هنا)، وعلى Colab بتكتب هنا في `docs/01_Hady_LOG.md` على Drive.

---

## 1) الهدف

أنا Hady، مسؤول عن **Data Engineering**: أحوّل الداتا الخام (`archive`: صور + JSON فيه polygons + أسماء classes فيتنامية) لـ **YOLO detection dataset نضيف، متقسّم 70/15/15، ومن غير data leakage**، وأطلّع منه `dataset.zip` متجمّد (frozen) باقي الفريق يعتمد عليه.

ليه ده مهم؟ كل اللي بعدي (Essa بيحلل، Omar بيدرّب، Saudi بيعرض) مبني على الـ dataset ده. لو فيه box بايظ أو صورة مكررة بين train و test، كل الأرقام بعد كده بتبقى **خادعة** (الموديل يبان أحسن من حقيقته).

## 2) المدخلات

| من | إيه |
|---|---|
| المستخدم / الـ coordinator | `D:\رواد\T c 1\archive` (قراءة فقط): `0Train_via_annos.json`, `0Val_via_annos.json`, `image/image/*.jpg` (11,621), `validation/validation/*.jpg` (2,324). على Colab: `MyDrive/car_damage_project/raw/archive.zip`. |
| الـ coordinator | `config.yaml`, `src/common.py` (`load_config`, `set_seed`, `class_names`, `print_env`), `src/logger.py` (`configure`, `log_result`), `docs/_team_brief.md`, والـ spec. |
| قرارات متفق عليها (spec section 1) | class mapping، قواعد الـ cleaning، split 70/15/15 + iterative stratification، duplicates (SHA-256 + pHash ≤5). |

تجاهلت `dataset and coco` و `dataset and sod` (خارج النطاق) — وفي `prepare_archive()` بتتخطّاهم وبتتخطّى ملفات `.ipynb` لو ظهروا في الـ zip.

---

## 3) المهام (Task by Task)

### Task 0 — إيجاد الداتا + copy/unzip على Colab + بناء عينة الاختبار

**عملت إيه:** (أ) `data_prep.find_archive_root / prepare_archive / resolve_archive_dir`. (ب) `src/sample.py` يبني `_local/sample_archive/` (200 صورة) بنفس شكل الـ archive.

**ليه:** على Colab قراءة 14k ملف صغير من Drive بطيئة جدًا (كل ملف = round-trip)، فبننسخ zip واحد كبير (قراءة تسلسلية سريعة) لـ `/content` ونفكه على الـ local disk. من غير كده الـ notebook ممكن ياخد ساعات. والعينة عشان نكتشف الـ bugs محليًا قبل ما نحرق وقت Colab.

**عملته إزاي:**
- `prepare_archive(cfg)`: لو `find_archive_root(archive_dir)` لاقى `*annos*.json` → skip (مش بنفك تاني). لو لأ → `shutil.copyfile(raw_zip → /content/_archive_copy.zip)` ثم `zipfile.extract` لكل member **ما عدا** `dataset and coco/sod` و`.ipynb`، وبعدها نمسح نسختنا المؤقتة من `/content`. `find_archive_root` بيدوّر لحد 3 مستويات، فلو الـ zip فيه فولدر أب زيادة (`archive/archive/...`) مش هيبوظ.
- `sample.py` (deterministic، seed 42) بيختار بالترتيب: (1) 6 duplicate groups كاملة (واحد على الأقل عابر train/val) + 3 أزواج borderline (Hamming 6–10)، (2) edge cases حقيقية: ≤4 صور فيها clip، ≤4 فيها manual-review، ≤3 فيها region مرفوضة، (3) كل class من الـ 7 في ≥10 صور، (4) الباقي random بنسبة train/val الأصلية (167/33). بينسخ الصور (copy) ويكتب JSON مقصوص بنفس محتوى الـ records الأصلي، بنفس structure الـ archive. بيحتاج hashes الداتا الكاملة (للـ duplicates) فبيستخدم cache `_local/full_scan/data_work/image_facts.csv` (أول مرة بياخد ~7 دقايق).

```python
# src/data_prep.py (مختصر)
root = find_archive_root(archive_dir)      # None لو مفيش داتا
if root is None: shutil.copyfile(raw_zip, local_zip); zipfile.extract(...)  # مع skip للـ coco/sod/.ipynb
```

**القرارات:** (1) مفتاح `local.archive_dir` في config هو مصدر الحقيقة للـ sample. (2) العينة مش random صرف؛ فيها حالات حدّية حقيقية عن قصد، عشان الـ notebook يتجرّب على مسارات الـ clip/manual-review/duplicates مش على الحالة السعيدة بس. (3) مسحت `_local/sample_archive` قبل إعادة البناء (ده output بتاعي، وفيه guard إن المسار جوه المشروع).

**النتيجة (local sample test):** `[sample] wrote 200 images` — train 167 / val 33، 452 regions، كل الـ 7 classes موجودة (`tray_son` 161, `rach` 71, `mop_lom` 68, `be_den` 46, `mat_bo_phan` 43, `thung` 33, `vo_kinh` 30). أسباب الاختيار: random_fill 151, class_coverage 20, dup_group 12, edge 11, borderline_pair 6. الأصل ما اتلمسش.
Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab` (وقت الـ copy/unzip).

**مشاكل قابلتني:**
- **bug في cache الـ `scan_images`:** أول مرة `sample.py` يعيد استخدام الـ cache طلع `KeyError: None of ['origin','image'] are in the columns`. السبب: الـ cache المحفوظ فيه عمودي `image/origin` وكنت بعمل merge مع `matched_df` اللي فيه نفس الأعمدة فبقوا `image_x/image_y`. **الحل:** `drop(columns=["image","origin"])` من الـ cache قبل الـ merge. (اتكشف لأن النوتبوك الأول ماكانش بيستخدم cache.)
- أول محاولة لتشغيل الـ full scan كانت في الخلفية بـ `&` جوه subshell فاتقتلت بعد ~10% وبرضه الـ tqdm ملا الـ output بآلاف الأسطر. **الحل:** `TQDM_DISABLE=1` في `full_scan.py/sample.py`، وتشغيل بدون `&` داخلي.

---

### Task 1 — Inventory (عدّ الصور والـ records والـ regions)

**عملت إيه:** `data_prep.discover_sources / load_annotations / inventory` → `inventory.csv` + `class_counts_by_origin.csv`.

**ليه:** لازم نعرف بالظبط معانا إيه قبل أي معالجة، ونقارنه بالأرقام اللي اتقالت لنا ("known facts") بدل ما نصدّقها.

**عملته إزاي:** بدوّر على أي `*.json` اسمه فيه `annos` (train/val من الاسم)، وفولدر الصور المقابل (`image/image` أو `image`، `validation/validation` أو `validation`). الـ JSON dict مفتاحه اسم الصورة (ويدعم list كمان). بنبني `records_df` (صورة، origin، عدد regions) و`regions_df` (كل region: `all_x, all_y, class`).

**القرارات:** الـ origin (train/val الأصلي) بنحتفظ بيه للـ traceability بس؛ الـ pool واحد (spec).

**النتيجة — full local annotation scan (مش Colab):**

| origin | صور على الـ disk | records | regions |
|---|---:|---:|---:|
| train | 11,621 | 11,621 | 30,046 |
| val | 2,324 | 2,324 | 6,035 |
| **total** | **13,945** | **13,945** | **36,081** |

الـ classes (regions): `tray_son`(scratch) 14,647 · `mop_lom`(dent) 5,681 · `rach`(torn) 5,509 · `mat_bo_phan`(missing_part) 2,818 · `be_den`(broken_lamp) 2,782 · `thung`(puncture) 2,423 · `vo_kinh`(broken_glass) 2,221.
**مقارنة بالـ known facts:** 13,945 صورة ✔ / 36,081 regions ✔ / 7 classes ✔ / nested folders ✔ (`image/image`, `validation/validation`). **مفيش أي اختلاف.** كمان: الصور كلها `.jpg`، الأسماء فريدة (مفيش تصادم بين train و val)، `name == key` في كل record، مفيش record بـ `regions=[]`.
local sample test (200 images): 167+33 صورة، 452 regions (الجدول التلقائي في `_local/docs/01_Hady_LOG.md`).
Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل:** مفيش في الخطوة دي.

---

### Task 2 — Parse + matching + class mapping (STRICT)

**عملت إيه:** `match_records` (record ↔ صورة بالاسم) و`check_classes` + `write_class_mapping` → `class_mapping.json`, `records_without_images.csv`, `images_without_records.csv`.

**ليه:** record من غير صورة أو العكس معناه بيانات ناقصة/غلط. وأي class غريب (إملاء مختلف، Rach بحرف كبير…) لو اتعامل معاه بتخمين هيبوظ الـ labels بصمت.

**عملته إزاي:** match exact بالاسم داخل كل origin. `check_classes` بيقارن كل `class` بالأسماء في `config.yaml`؛ لو فيه اسم غريب بيرمي `UnknownClassError` برسالة فيها الاسم وعدد الـ regions ومثال صور وأقرب أسماء معروفة (`difflib`) — **ومفيش auto-mapping**.

**القرارات:** strict بالحرف (case-sensitive، من غير trim). أي صورة من غير record **بتتستبعد** (مش بنعتبرها background لأننا مش عارفين هل هي نضيفة ولا مش متعلّمة).

**النتيجة — full local annotation scan:** records بدون صور: **0** ؛ صور بدون records: **0** ؛ parse problems: **0** ؛ classes غريبة: **0** (الـ 7 أسماء المعروفة بس). local sample test: نفس الشيء (0/0/0). Colab: `⏳ ...`.
اختبار synthetic (`tests/test_synthetic_edge_cases.py`) أثبت إن الكود بيكتشف record بدون صورة وصورة بدون record، وإن `"Rach"` بيوقف التشغيل بـ `UnknownClassError`.

**مشاكل:** مفيش.

---

### Task 3 — polygon → box → cleaning rules → YOLO

**عملت إيه:** `data_prep.scan_images` (الأبعاد الحقيقية + EXIF + SHA-256 + pHash في pass واحد) و`clean_regions` و`make_review_overlays` و`decide_pool`.

**ليه:** الـ labels لازم تكون boxes صحيحة جوه حدود الصورة؛ box بيعدّي الحدود أو بعرض صفر بيعمل أخطاء training (أو Ultralytics بيرفض الصورة كلها). والأبعاد لازم تتقرا من كل صورة لأن الأحجام مختلفة (فعلاً: **69 مقاس مختلف**).

**عملته إزاي (ترتيب القواعد لكل region):**
1. `len(all_x) != len(all_y)` أو polygon فاضي/غير رقمي → **exclude** (`exclusion_log`).
2. box = `min/max` للـ polygon. لو `width<=0` أو `height<=0` → **exclude**.
3. `overflow = max(0, -x_min, -y_min, x_max-W, y_max-H)`: **> 5px** → `manual_review.csv` + overlay في `reports/review_overlays/` + استبعاد لحد المراجعة؛ **0<overflow≤5** → clip لحدود الصورة + `correction_log.csv`.
4. بعد الـ clip لو بقى width/height ≤ 0 → exclude.
5. YOLO: `xc=(x0+x1)/2/W`, `yc=(y0+y1)/2/H`, `w=(x1-x0)/W`, `h=(y1-y0)/H` بـ 6 decimals، ونتأكد إنها في (0,1].

```python
sides = {"left": -x0, "top": -y0, "right": x1 - W, "bottom": y1 - H}
overflow = max(0.0, *sides.values())
if overflow > tol: ...manual_review...
```
الحدود `[0,W]×[0,H]` (إحداثيات متصلة: `x_max == W` مقبول وبيدّي 1.0). الـ overlay: الـ polygon والـ box الأحمر المشكوك فيه، حدود الصورة بالأصفر، باقي الـ regions أخضر، وفيه padding حوالين الصورة عشان الـ overflow يبان.
كل log فيه: image, origin, region_idx, class_id, class_name, old_coords, new_coords, reason.

**القرارات:**
- **tolerance = 5px** (spec). الـ coordinates الحدّية: x_max == W مش overflow.
- **الصور اللي فيها region راحت manual_review: بنستبعد الصورة كلها (`partial_image_policy: drop_image_on_review`)** — ده **قرار مني خارج حرف الـ spec** (الـ spec بيقول نستبعد الـ box). السبب: لو شلنا الـ box بس وأبقينا الصورة، ضرر حقيقي هيتعلّم كـ background → الموديل يتعاقب على إنه يكتشفه (label noise). التكلفة الحقيقية: **249 صورة (~1.8%)**. البديل `keep_image` بتغيير سطر واحد في `config.yaml`. **اتأكد من المستخدم ✔** (الجولة التانية، Task 9).
- region invalid/zero-size في صورة فيها boxes سليمة تانية: نشيل الـ region بس، والصورة تفضل (junk annotation).
- **الصور اللي كل boxes بتاعتها اتشالت بالـ cleaning → مستبعدة** (مش background) لأن فيها ضرر مش متعلّم. أما record أصلي `regions=[]` → **background** (label فاضي) لتقليل الـ false positives. (الحالة دي **مش موجودة في الداتا الحقيقية** — 0 — اتجرّبت بالـ synthetic test بس.)
- EXIF: بنسجّل `exif_orientation` لأن Ultralytics بيطبّق الـ rotation وبيبوّظ الـ labels لو الـ orientation ≠ 1.

**النتيجة — full local annotation scan:**
- 36,081 regions → **35,795 boxes صالحة**، **1,335 اتعمل لهم clip** (≤5px)، **253 region في manual_review** (في **249 صورة**؛ overflow: min 6px، median 10px، 90th percentile ≈31px، أكبر واحد 1228px؛ 148 من تحت و105 من يمين)، و**33 region مستبعدة تانية**: 32 بسبب صور تالفة + 1 zero-size (`16012020_104036image125354.jpg`، `scratch`).
- **16 صورة تالفة (truncated/broken JPEG)**: PIL مش قادر يفك تشفيرها كلها (14 train + 2 val)، مثلًا `OSError: image file is truncated`/`broken data stream`. اتستبعدت (32 region).
- أبعاد الصور: 69 مقاس؛ الأشهر 800×600 (4,491) و2016×1512 (4,339) و1632×1224 (2,787) و1066×600 (1,124) و204×153 (304). **EXIF orientation ≠ 1: صفر.**
- local sample test (200 images): 441 box صالح، 16 clip، 7 manual review، 3 regions من صور تالفة (2 صورة)، 1 zero-size.
- Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل قابلتني:**
- اكتشفت الـ 16 صورة التالفة بس لأن الـ scan بيعمل decode كامل (`im.load()`)؛ لو كنت اكتفيت بـ `Image.open()` (قراءة header بس) كانوا عدّوا وكان التدريب هيرمي warnings أو يتجاهلهم صامتًا. **لسه محتاج قرار:** نصلّحهم (`ImageFile.LOAD_TRUNCATED_IMAGES=True`) ولا نسيبهم مستبعدين؟ دلوقتي مستبعدين.
- تحليل overflow: أكتر من نص حالات المراجعة بين 6 و10px — يعني غالبًا overshoot بسيط من الـ annotator، مش أخطاء حقيقية. ده بيدعم إن المراجعة اليدوية هتبقى سريعة (انظر الـ overlays).

---

### Task 4 — Duplicates (SHA-256 + pHash، union-find)

**عملت إيه:** `src/dup_detect.py` → `duplicate_groups.csv` (image, origin, duplicate_group_id, group_size, sha256, phash, reason)، `duplicate_group_summary.csv`، `borderline_pairs.csv`.

**ليه:** نفس السيارة/نفس الصورة لو بقت في train و test، الموديل "يحفظها" والـ test يبقى مضلل = **data leakage**.

**عملته إزاي:** (1) SHA-256 لكل ملف → نفس الـ hash = exact duplicate. (2) pHash (64 bit) لكل صورة بـ `imagehash.phash`. (3) مسافة Hamming بين كل الأزواج (numpy vectorized بـ chunks، XOR + popcount — ثواني لـ 14k صورة). (4) أزواج ≤5 + exact → union-find (connected components) عشان A~B و B~C يبقوا نفس الـ group. (5) أزواج 6–10 → `borderline_pairs.csv` فقط، **بدون تجميع**. `duplicate_group_id` = `G00001...` مرتبة بأصغر اسم صورة في الـ group (ثابتة بين التشغيلات). **مفيش أي تجميع بالـ filename/timestamp.**

**القرارات:** thresholds من الـ config (5 و10). 64-bit pHash. الصور التالفة مبتتحسبش (مفيش hash).

**النتيجة — full local export (بعد مراجعة الـ borderline، انظر Task 9):** 13,929 صورة اتحسب لها hash. قبل المراجعة: 248 group فيها أكتر من صورة (499 صورة)، 73 group عابر train/val. **بعد دمج 74 زوج borderline اتأكد إنهم duplicates:** **314 group** فيها أكتر من صورة (**636 صورة**: 307 بحجم 2، 6 بحجم 3، 1 بحجم 4)، أكبر group = 4، و**97 group عابر train و val الأصليين** (يعني الـ split الأصلي كان فيه leakage أكبر مما كان باين). exact edges = 18، near edges (غير exact) = 237. الـ 158 زوج borderline (6–10): **74 duplicate و84 not_duplicate** (التفاصيل في Task 9).
local sample test (200): 6 groups (12 صورة) + 3 borderline (منهم 1 اتدمج بعد المراجعة). Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل:** مفيش bugs. ملحوظة: pHash بيتعامل مع الصورة grayscale 32×32 فبيشوف التشابه العام؛ ممكن يجمّع صورتين مختلفتين فعلًا لو composition قريب جدًا (false positive) — مش حاسس إنه حصل في الـ groups الصغيرة، بس مش راجعتها بصريًا كلها.

---

### Task 5 — Pool + group-aware iterative stratified split 70/15/15

**عملت إيه:** `data_prep.decide_pool` + `src/split.py` → `pool_decisions.csv`, `split_manifest.csv`, `split_class_proportions.csv`.

**ليه:** (أ) split عشوائي بسيط ممكن يسيب class نادر (puncture, broken_glass) تقريبًا غايب من val/test. (ب) وممكن يفصل نسختين من نفس الصورة على splitين. لازم الاتنين مع بعض.

**عملته إزاي:**
1. **Pool:** كل صورة ليها قرار + سبب (`keep` / `keep_background` / `exclude`). صور بدون record، تالفة، أو محجوزة للمراجعة → exclude (وتتسجّل كـ `IMAGE-LEVEL:` في `exclusion_log.csv`).
2. **عنصر التقسيم = الـ duplicate group مش الصورة.** لكل group vector: `[عدد الصور, عدد instances class0, ..., class6]` (مجموع أعضاءه).
3. **Iterative stratification (Sechidis 2011) على الـ groups:** desired لكل split = `ratio × total` لكل عمود. كل خطوة: أندر class لسه فيه عناصر غير موزّعة → نوزّع الـ groups اللي فيها الـ class ده (الأكبر الأول) على الـ split اللي لسه محتاج أكتر منه (tie-break: الأكتر احتياجًا للصور ثم random بـ seed 42). الصور بدون boxes في الآخر.
4. **Local-search refinement** (`_refine`): بعد الـ greedy بحرّك groups كاملة بين الـ splits لو ده بيقلّل `Σ((assigned−desired)/total)²` على كل الأعمدة (الصور + الـ 7 classes).
5. `check_no_group_leak` + `validate_export` بعدين بيتأكدوا إن مفيش group في أكتر من split.

**القرارات:**
- **ليه مش `iterstrat` الجاهزة؟** بتعامل كل عنصر بوزن 1 وlabels ثنائية؛ عندنا groups بأوزان مختلفة (1–4 صور) و**counts** مش presence. فكتبت نسخة تحترم الأوزان. (الفرق عن الـ paper: داخل الـ class الأكبر أولًا.)
- **instances مش presence** هو الأساس لأن mAP بيتحسب على instances.
- **الـ refinement اتضاف بسبب مشكلة حقيقية:** الـ greedy لوحده على الداتا الكاملة أدّى classes ممتازة (انحراف ≤0.02 نقطة) **بس الصور طلعت 66.8% / 16.6% / 16.6%** مش 70/15/15، لأن train خد groups فيها boxes كتير. بعد الـ refinement: 69.99/15.01/15.00 والـ classes لسه ≤0.02. (جرّبت الاتنين على نفس الـ pool وقارنتهم.)
- ratios و seed من `config.yaml` (70/15/15، 42).

**النتيجة — full local export (بعد دمج الـ borderline وبعد القرارات النهائية):** pool = **13,680 صورة** و**265 مستبعدة** (249 manual-review + 16 broken JPEG، كلهم اتنسخوا لـ quarantine). الـ boxes في الـ pool = **35,410**.

| split | images | % | groups | boxes | % |
|---|---:|---:|---:|---:|---:|
| train | 9,576 | 70.00 | 9,266 | 24,787 | 70.00 |
| val | 2,050 | 14.99 | 2,047 | 5,314 | 15.01 |
| test | 2,054 | 15.01 | 2,050 | 5,309 | 14.99 |

عدد instances لكل class (train / val / test): broken_lamp 1925/413/412 · missing_part 1938/415/415 · dent 3900/836/836 · torn 3789/812/812 · puncture 1680/360/360 · scratch 10065/2159/2155 · broken_glass 1490/319/319. النسب % لكل class: كلها ضمن **±0.02 نقطة مئوية** من 70/15/15 (أسوأ: broken_lamp 70.00/15.02/14.98، broken_glass 70.02/14.99/14.99). **0 group leaks.** نسبة الصور اللي فيها الـ class مش متساوية تمامًا (مثلًا puncture: 62.96/18.74/18.31) لأن التوازن على instances مش على presence.
local sample test (200 images → 191 في الـ pool): train 131 / val 30 / test 30؛ انحراف الـ classes أكبر (العينة صغيرة)، فمفيش استنتاج من العينة، المرجع الـ full export.
Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.

**مشاكل:** مشكلة نسبة الصور 66.8% (فوق) → اتحلت بالـ refinement.

---

### Task 6 — Export (copy) + data.yaml

**عملت إيه:** `src/export_dataset.py`: `export_dataset`, `write_data_yaml`.

**ليه:** Ultralytics محتاج structure ثابت (`images/<split>`, `labels/<split>` بنفس الـ stem).

**عملته إزاي:** `shutil.copyfile` لكل صورة للـ split بتاعها + ملف `.txt` (`class_id xc yc w h` بـ 6 decimals؛ صورة background = ملف فاضي). لو فيه export قديم (`images/`, `labels/`, `data.yaml`) بيتمسح الأول (ده output بتاعنا) — وفيه guard إن `dataset_dir` مش هو/أب/ابن الـ archive الأصلي. بعدين `data.yaml`.

**القرارات:** `path` في `data.yaml` **مطلق** = `dataset_dir` الحالي (ليه؟ Ultralytics بيحل path النسبي نسبةً لـ `datasets_dir` بتاعه مش لمكان الـ yaml، فممكن يبوظ). `write_data_yaml(dataset_dir, class_names)` ممكن تتنادى تاني في أول أي notebook بعد الـ unzip. **اتجرّب:** `ultralytics.data.utils.check_det_dataset('_local/dataset/data.yaml')` حمّله ورجّع `nc=7` والـ names الصح (نسخة 8.4.218). (ملحوظة: نزّل `Arial.ttf` في config folder بتاع Ultralytics — أثر جانبي غير مؤذي.)

**النتيجة (local sample test, 200 images):** 191 صورة اتنسخت (train 131/val 30/test 30)، 429 label row. Colab: `⏳ ...`.

**مشاكل:** مفيش.

---

### Task 7 — Validation على الملفات المصدّرة

**عملت إيه:** `src/validate_export.py` → `final_validation_report.csv` (check, status, n_checked, n_failed, details).

**ليه:** التحقق من الـ DataFrames في الذاكرة مش بيثبت إن اللي اتكتب على الـ disk سليم (ممكن copy يفشل، label يتكتب غلط، إلخ).

**عملته إزاي:** الكود بيقرا من `dataset_dir` نفسه ومن `duplicate_groups.csv`, `split_manifest.csv`, `boxes_clean.csv` على الـ disk: data.yaml (names/nc/path/splits) · كل صورة تتفتح (verify + full decode) · كل صورة ليها label بنفس الـ stem والعكس · كل row = 5 fields رقمية · class id صحيح 0–6 · القيم في (0,1] · الـ box جوه الصورة · مفيش اسم صورة في splitين · مفيش صورتين بنفس SHA-256 عبر splits (بنعيد حساب الـ hash من الملفات المصدّرة) · مفيش duplicate group عبر splits · الـ manifest = الفولدرات بالظبط · عدد rows كل label = `boxes_clean`.

**القرارات:** أي FAIL → الـ notebook بيعمل `assert` ويمنع الـ zip.

**النتيجة (local sample test, 200 images):** **كل الـ checks = PASS** (13 check + INFO: 0 background label files). مثلًا: 191 صورة بتفتح، 429 rows صحيحة، 0 group leak. Colab: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`.
**اختبار سلبي (synthetic test):** كتبت bytes عشوائية على صورة مصدّرة → الـ check "every image opens" فشل فعلًا. يعني الـ validator بيكتشف الأخطاء مش بيقول PASS دايمًا.

**مشاكل:** مفيش.

---

### Task 8 — Zip

**عملت إيه:** `zip_dataset` → `dataset.zip` (محتوى `dataset_dir` في root الـ zip: `images/`, `labels/`, `data.yaml`).
**ليه:** Omar يفكّه بسرعة على `/content/dataset` بدل ما يقرا 14k ملف من Drive.
**عملته إزاي:** `zipfile` (الصور STORED لأن JPEG مبيتضغطش، والباقي DEFLATED) + `testzip()` للتأكد.
**النتيجة (local sample test):** 383 ملف، 30.84 MB، `testzip` = None (سليم). Colab: `⏳ ...`
**بعد كده الداتا frozen** — أي تعديل لازم سبب مسجّل.
**مشاكل:** مفيش.

---

### اختبارات إضافية

- `tests/test_synthetic_edge_cases.py` (ينجح: `ALL SYNTHETIC EDGE-CASE TESTS PASSED`): بيبني archive مصطنع فيه clip, review, len-mismatch, zero-width, حد الصورة بالظبط، background، صورة كلها boxes بايظة، orphans، duplicates (exact + near، عبر train/val)، class مكتوب غلط، وملف مصدّر تالف — ويتأكد إن كل حالة بتتعامل صح.
- النوتبوك اتشغّل end-to-end محليًا بـ `jupyter nbconvert --execute` على العينة (mode=local): **بدون أخطاء**.
- تحذير pandas `FutureWarning` عن `concat` — غير مؤثر.


### Task 9 — الجولة التانية: قرارات المستخدم (quarantine + مراجعة borderline + full export)

**قرارات المستخدم (اتأكدت من الـ coordinator):** (1) استبعاد الصورة كلها لو فيها box في manual-review (`partial_image_policy = drop_image_on_review`) ✔. (2) الـ 16 صورة التالفة تفضل مستبعدة ✔. (3) **مفيش حذف نهائي**: الصور المستبعدة تتنسخ (COPY) لـ quarantine، والـ archive الأصلي ما يتلمسش. (4) فحص الـ 158 زوج borderline فعليًا + دمج الحقيقي منهم + إعادة الـ split. (5) إعادة الـ validation الكاملة + export حقيقي منفصل. (6) تحديث اللوج.

#### 9.1 Quarantine (نسخ الصور المستبعدة)

**عملت إيه:** `data_prep.quarantine_images` بتنسخ كل صورة `decision == exclude` لـ `<quarantine_dir>/<reason_code>/<image>`، وبتكتب `quarantine_manifest.csv` (image, origin, reason_code, reason, src_path, quarantine_path, size_ok). مفتاح جديد في `config.yaml` (colab + local): **`quarantine_dir`** (colab: `MyDrive/car_damage_project/data_work/quarantine` على Drive؛ local: `_local/data_work/quarantine`) وضفته لـ `PATH_KEYS` في `src/common.py` (تعديل صغير في ملف الـ coordinator، متسجّل هنا).
**ليه:** عشان أي حاجة اتستبعدت تفضل متاحة للمراجعة من غير ما ننسخ من الـ archive تاني، ومفيش حاجة تتمسح.
**عملته إزاي:** `shutil.copyfile` (مش move/delete) + guard إن `quarantine_dir` مش جوه/أب الـ archive + تحقق إن حجم النسخة = حجم الأصل (`size_ok`). `exclusion_log.csv` اتزوّد بعمودين: **`reason_code`** (`broken_jpeg` / `manual_review_box` / `zero_size` / `len_mismatch` / `invalid_polygon` / `all_regions_invalid` / `no_annotation_record` / `no_image_file`) و**`quarantine_path`**. سبب الاستبعاد على مستوى الصورة بقى فيه تفاصيل: مثلًا `manual_review_box: region(s) 2,5 overflow > tolerance; whole image held out…` و`broken_jpeg: image unreadable (OSError: …)`. الـ notebook بينفّذ ده على Colab كمان (الـ quarantine على Drive حسب `config.yaml`).
**القرارات:** الـ quarantine بيتبني بـ `reason_code` فولدرات. zero-size region في صورة سليمة بتفضل في الـ dataset (بنشيل الـ region بس) فمش بتتنسخ.
**النتيجة — full local export:** **265 صورة اتنسخت** (16 `broken_jpeg` + 249 `manual_review_box`)، حجمهم ≈ 41 MB، كل النسخ اتـverify بالحجم (`size_ok` = True للكل). `exclusion_log.csv` فيه 551 صف: `manual_review_box` 502 (253 region + 249 image-level)، `broken_jpeg` 48 (32 region + 16 image-level)، `zero_size` 1. الـ archive الأصلي لسه 13,945 صورة (متعدّة بعد الشغل).
local sample test: 9 صور في quarantine (2 broken_jpeg + 7 manual_review_box).
**مشاكل:** اختبار synthetic اتحدّث (يتأكد إن النسخة موجودة والأصل لسه موجود وإن `quarantine_path` في الـ log) — بينجح.

#### 9.2 مراجعة الـ 158 زوج borderline (Hamming 6–10)

**عملت إيه:** `src/borderline_review.py` + `borderline_overrides.csv` + `borderline_review.csv` + contact sheets (16 صورة montage في `reports/borderline_sheets/`، كل زوج جنب بعض + metrics) واتفرجت على الـ 16 sheet كلهم بالـ Read tool وقرّرت زوج زوج.
**ليه:** pHash 64-bit وحده بيدّي false positives (صور بيضاء مسطحة) وfalse negatives (نفس المشهد بكاميرا اتحركت شوية). الأزواج دي هي بالظبط اللي ممكن تعمل leakage لو اتفرّقت على splits.
**عملته إزاي (metrics آلية لكل زوج):** SSIM على grayscale 256×256؛ pHash بمقياس تاني (hash_size=16 = 256 bit، مقسوم على 256)؛ ORB (1000 feature) + ratio test + RANSAC homography => عدد الـ inliers ونسبتهم؛ تطابق الـ aspect ratio (±2%). verdict آلي: `duplicate` (SSIM≥0.80 أو ORB ratio≥0.35 مع ≥40 inliers، وبنفس aspect)، `not_duplicate` (SSIM<0.45 و ORB ratio<0.15)، غير كده `uncertain`. بعد كده **الفحص البصري** (override لكل الـ 158).
**معيار القرار البصري (مكتوب عشان يتعاد):** الزوج **duplicate** = نفس اللقطة/المشهد (نفس العربية + نفس الضرر + نفس الإطار تقريبًا) مع اختلاف بسيط في زاوية الكاميرا أو الـ crop أو الـ zoom — يعني لقطات burst متتالية. ده هو اللي بيعمل leakage (الموديل بيشوف نفس الضرر في train و test). **not_duplicate** = عربية/لوح/ضرر مختلف، أو نفس العربية من زاوية/موضع ضرر مختلف تمامًا. (المراجعة بالنظر للصورة بس؛ **ما استخدمتش الـ timestamps في الأسماء**، ولا في التجميع ولا في القرار.)
**القرارات:** لو الزوج مش واضح بالنظر → `not_duplicate` (مبندمجش بالشك لأن الدمج بيقلل مرونة الـ split) — لكن الأغلبية كانت واضحة. الـ verdict النهائي (`verdict`) + `method` (`manual_visual (override)`) + `note` في `borderline_review.csv`.
**النتيجة — full local export:** من 158 زوج: **74 duplicate (مدموجين)** و**84 not_duplicate**. حسب الـ Hamming: 6 → 12 dup / 3 not؛ 8 → 14 / 12؛ 10 → 48 / 69. **الـ metrics الآلية لوحدها مش موثوقة:** من 20 زوج verdict آلي = duplicate طلع منهم 14 فعلًا و**6 false positives** (مثلاً SSIM=0.878 و0.856 لصور ألواح بيضاء مسطحة مختلفة: `02012020_100024image324498 | 26102020_085635image735007` و`02012020_100024image324498 | 15012020_105530image645451`)؛ ومن 53 زوج آلي = not_duplicate طلع **17 duplicate فعلًا** (مثلاً `14012020_102319image614443 | 14012020_102341image937459` نفس الـ taillight)؛ ومن 85 `uncertain` طلع 43 dup و42 not. أمثلة duplicate مؤكدة بالنظر: `06012020_084903image53938 | 06012020_084843image308424` (نفس الـ windshield)، `25112020_140838image888723 | 25112020_140840image732392` (نفس الـ bumper والسهم الأزرق)، `07012020_102106image282707 | 07012020_102106image693574` (نفس مراية مكسورة). أمثلة not_duplicate: `08012020_110243image732781 | 30012020_103523image327235` (نفس نوع العربية، ضرر وزاوية مختلفين). النتيجة بعد الدمج: groups فيها >1 صورة من 248 → **314** (636 صورة)، وgroups عابرة train/val من 73 → **97**، أكبر group = 4.
**مشاكل:** (1) متوقعتش إن الـ metrics الآلية ضعيفة للدرجة دي (17 من 53 "not_duplicate" كانوا duplicate) — لولا الفحص البصري كان هيحصل leakage؛ (2) ORB بيفشل على الأسطح المسطحة والمنعكسة (لون موحّد) فبيدي 0 inliers لأزواج هي نفس الصورة بالنظر؛ (3) زوجين (`#21,#22`: crop مقرّب مقابل لقطة أوسع لنفس المشهد) قرّرتهم duplicate بتقدير بصري (أقل يقين) — الدمج هنا آمن لأنه بيأثّر على التقسيم بس (مفيش صورة بتتمسح).

#### 9.3 إعادة الـ split والـ full export والـ validation

**عملت إيه:** `python -X utf8 src/full_scan.py --export` => pipeline كامل على الداتا الكاملة مع **export حقيقي** (نسخ الصور) في `_local/full_dataset_check/` (**منفصل** عن `_local/dataset` و`_local/data_work` اللي Essa وOmar بيجرّبوا عليهم؛ ما لمستهمش)، وvalidation على الملفات المصدّرة، وzip. كمان شغّلت النوتبوك على العينة بـ `CDP_OUT_ROOT=_local/hady_sample_run` (متغيّر بيحوّل كل المخرجات لفولدر منفصل، اتضاف لخلية الـ setup).
**النتيجة — full local export:**
- **`final_validation_report.csv`: كل الـ 13 check = PASS** (0 FAIL): 13,680 صورة بتفتح (full decode)، 35,410 label row صحيحة (5 fields، IDs 0–6، القيم في (0,1]، الـ box جوه الصورة)، مفيش صورة في splitين (بالاسم ولا بـ SHA-256 للملفات المصدّرة)، **مفيش duplicate group عبر splits**، الـ manifest يطابق الفولدرات، عدد rows كل label = `boxes_clean`. (0 background images في الداتا.)
- `data.yaml` اتحمّل بـ `ultralytics.data.utils.check_det_dataset` (nc=7).
- الـ zip: `dataset.zip` **2,268.7 MB، 27,361 ملف، `testzip` = None**.
- الـ Final Dataset: **13,680 صورة / 35,410 box** (متوسط 2.59 object/صورة، median 2، max 20). توزيع الـ classes (instances): scratch 14,379 (40.61%) · dent 5,572 (15.74%) · torn 5,413 (15.29%) · missing_part 2,768 (7.82%) · broken_lamp 2,750 (7.77%) · puncture 2,400 (6.78%) · broken_glass 2,128 (6.01%) — imbalance ratio ≈ 6.8 (max/min). أحجام الـ splits في Task 5 فوق.
- الوقت: ~20 دقيقة على جهازي للـ pipeline كله (الـ hashes كانت cached من قبل؛ الـ validation (full decode + re-hash) والـ zip (2.27 GB) هم الأطول). تقدير Colab: **لسه ما اتقاسش**.
**القرار:** كل الاختبارات عدّت => **بنعتمد الـ full local export ده كتعريف الـ Final Dataset** (نفس الكود هو اللي هيشتغل على Colab). الـ pool نفسه (13,680) ما اتغيّرش بدمج الـ borderline؛ اللي اتغيّر هو توزيع الـ groups على الـ splits.
**مشاكل قابلتني:**
- أول محاولة `patch` للـ pipeline بـ heredoc فشلت بـ `AssertionError` (نص الـ replace ما طابقش الملف بسبب الـ line-continuations) — حلّيتها بكتابة الـ patch في script منفصل واستبدال بالـ markers.
- سطر غلط في `orb_inliers` (`return len(good) and 0, 0.0`) اتصلح لـ `return 0, 0.0`.
- أول ما شغّلت النوتبوك على العينة بعد الجولة الأولى كان بيكتب في `_local/data_work` و`_local/dataset` (اللي الباقي بيستخدموهم) — الجولة دي اتفادت ده بـ `CDP_OUT_ROOT`.
- ملحوظة: فولدر `_local/dataset` و`_local/data_work` اتعدّل في الوقت ده (data.yaml, `labels.cache`) بواسطة أعضاء تانيين مش أنا — مفيش حاجة من كودي بتكتب هناك.
**اختبارات:** `tests/test_synthetic_edge_cases.py` ينجح (محدّث للـ quarantine). النوتبوك على العينة (`mode=local`، `CDP_OUT_ROOT`): بدون أخطاء، 13 check = PASS.

---

## 4) الملفات اللي طلّعتها

| ملف | محتواه |
|---|---|
| `src/data_prep.py` | inventory، parsing، matching، facts، cleaning، overlays، pool decisions |
| `src/dup_detect.py` | SHA-256 + pHash + union-find |
| `src/split.py` | group-aware iterative stratification + refinement + reports |
| `src/export_dataset.py` | export (copy) + `data.yaml` + zip |
| `src/validate_export.py` | validation للملفات المصدّرة |
| `src/pipeline.py` | `step_*` functions (النوتبوك بيناديها) + `run_all` |
| `src/borderline_review.py` | مراجعة أزواج borderline: SSIM + ORB/RANSAC + pHash-256 + overrides + contact sheets |
| `borderline_overrides.csv` (root) | قرارات الفحص البصري اليدوي لـ 158 زوج (image_a,image_b,verdict,note) |
| `src/sample.py` | بناء `_local/sample_archive` (`python -X utf8 src/sample.py`) |
| `src/full_scan.py` | full local annotation scan → `_local/full_scan/summary.md/json` |
| `tests/test_synthetic_edge_cases.py` | اختبار الحالات الحدّية المصطنعة |
| `notebooks/01_Hady_Data_Engineering.ipynb` + `notebooks/_build/build_01.py` | النوتبوك ومولّده (nbformat) |
| `config.yaml` (تعديل صغير) | أضفت `cleaning.background_policy` و`cleaning.partial_image_policy` |
| **`<data_work>/`** | `class_mapping.json` · `inventory.csv` · `class_counts_by_origin.csv` · `records_without_images.csv` · `images_without_records.csv` · `image_facts.csv` (size/EXIF/sha256/phash/خطأ) · `boxes_clean.csv` (الـ boxes الصالحة في الـ pool بالبكسل + normalized) · `correction_log.csv` · `exclusion_log.csv` (region-level + `IMAGE-LEVEL:`) · `manual_review.csv` · `pool_decisions.csv` · `duplicate_groups.csv` · `duplicate_group_summary.csv` · `borderline_pairs.csv` · `split_manifest.csv` (image, split, duplicate_group_id, origin, n_boxes) · `split_class_proportions.csv` · `final_validation_report.csv` · `borderline_review.csv` (image_a,image_b,hamming,ssim,phash256_norm,orb_inliers,orb_ratio,same_aspect,auto_verdict,verdict,method,note) · `quarantine_manifest.csv` · `quarantine/<reason_code>/<image>` (نسخ) |
| `<reports>/review_overlays/*.jpg` | overlay لكل region محتاجة مراجعة |
| `<reports>/borderline_sheets/*.jpg` | contact sheets (16) لأزواج الـ borderline بالـ metrics |
| `<dataset_dir>/` و `dataset.zip` | `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml` |

الـ **contract** النهائي مطابق للـ brief: labels بـ `class_id xc yc w h` (6 decimals)، `data.yaml` فيه `path` مطلق + `train/val/test: images/<split>` + `nc: 7` + `names: {0..6}` بالأسماء النهائية (0 broken_lamp, 1 missing_part, 2 dent, 3 torn, 4 puncture, 5 scratch, 6 broken_glass).

## 5) إزاي تعيد الشغل من الأول على Colab

1. ارفع مجلد `car_damage_project/` (من غير `_local/`) على `MyDrive/car_damage_project/`.
2. ارفع `archive.zip` في `MyDrive/car_damage_project/raw/` (ملحوظة: ممكن يكون جواه فولدر `archive/` أب — الكود بيتعامل).
3. افتح `notebooks/01_Hady_Data_Engineering.ipynb` في Colab → **Runtime: CPU** كفاية.
4. شغّل الخلايا بالترتيب (Run all). أول خلية بتعمل mount لـ Drive وتثبّت `imagehash tabulate tqdm` (اطلب الإذن في popup الـ Drive).
5. المتوقع: الـ scan (SHA/pHash لـ 13,945 صورة) أطول خطوة؛ محليًا خد ~7 دقايق على جهازي (تقدير — **لسه ما اتقاسش على Colab**)، وبعدها تقريبًا ثواني للـ split، ودقايق للـ copy والـ zip. `image_facts.csv` بيتحفظ فلو انقطع الاتصال، إعادة التشغيل بتعدّي الصور اللي اتحسبت.
6. لو الـ unzip انقطع: امسح `/content/archive` وشغّل الخلية تاني (بتفك من الأول لو مفيش `*annos*.json`).
7. تأكد إن آخر خلية طبعت `ALL CHECKS PASSED` وإن `dataset.zip` ظهر في `MyDrive/car_damage_project/`. راجع `reports/review_overlays/` و`data_work/manual_review.csv` و`borderline_pairs.csv` (مراجعة بشرية).
8. الأرقام الكاملة هتظهر تحت في الآخر كـ "📊 نتيجة تلقائية" بتاعة `FULL RUN (Colab)`.

---

## 6) مفاهيم لازم تفهمها

**YOLO format و normalization.** كل صورة ليها ملف `.txt` بنفس الاسم، وكل سطر = object: `class_id x_center y_center width height`، والأرقام الأربعة **نسب من 0 لـ 1** من عرض/ارتفاع الصورة (مش بكسل). مثال: صورة 800×600 وbox من (100,60) لـ (300,360) → عرض 200 وارتفاع 300، المركز (200,210) → `xc=200/800=0.25`, `yc=210/600=0.35`, `w=200/800=0.25`, `h=300/600=0.5` ⇒ `2 0.250000 0.350000 0.250000 0.500000`. ليه نسب؟ عشان الموديل يشتغل على أي حجم صورة بعد الـ resize. ولازم نقسم على **أبعاد الصورة الأصلية الحقيقية** — لو افترضنا مقاس ثابت والصور مختلفة، الـ boxes هتتزحلق.

**Polygon → bbox.** الـ annotation عبارة عن polygon (نقط). Detection بيحتاج مستطيل: أصغر/أكبر x و y. مثال: نقط x=[10,50,30], y=[5,20,40] → box (10,5)–(50,40). بنخسر شكل الضرر الدقيق (ده بيتحل بـ seg كـ upgrade اختياري). (IoU مش مستخدم في شغلي.)

**Overflow & clipping.** لو الـ polygon خرج عن حدود الصورة بكام بكسل (غالبًا غلط تلقائي في الأداة)، ≤5px نقصّه للحد (فرق تافه)، أكتر من كده مش بنخمّن ونسيبه لمراجعة بشرية.

**SHA-256 vs pHash و Hamming distance.** SHA-256 = بصمة للـ bytes: تغيير بكسل واحد → بصمة مختلفة تمامًا؛ بيلقط النسخ المطابقة بالظبط بس. **pHash** (perceptual hash) = بصمة 64-bit لـ "شكل" الصورة (بيصغّر الصورة، يعمل DCT، ياخد الترددات المنخفضة) فصورة مضغوطة/متصغّرة/معدّلة قليلًا بتديك hash قريب. **Hamming distance** = عدد البتات المختلفة بين hashين (مثال: `1011` و`1001` → مسافة 1). مسافة ≤5 من 64 = "نفس الصورة تقريبًا"؛ 6–10 = مشكوك فيه فبنراجعه بإيدينا ومبنجمّعش تلقائيًا.

**Union-find.** هيكل بيجمّع العناصر في مجموعات: لو A~B و B~C يبقى A,B,C مع بعض (connected components) حتى لو A و C مش قريبين مباشرة. عيبه المحتمل (chaining) — راقبته: أكبر group طلع 4 بس.

**Data leakage.** إن معلومة من الـ test "تسرّب" للـ training. هنا: صورتين شبه بعض واحدة في train والتانية في test → الموديل شافها فعلاً → دقة test مزيّفة. اكتشفنا 73 group عابر train/val الأصليين، يعني الـ split الأصلي نفسه كان فيه leakage.

**Iterative stratification.** عشان كل صورة فيها أكتر من class (multi-label)، الـ stratified split العادي مبيشتغلش. الفكرة: ابدأ بأندر class ووزّع الأمثلة بتاعته أول بحيث كل split ياخد نسبته، وكمّل للأكتر شيوعًا (الأندر هو الأصعب في الموازنة فلازم ياخد الأولوية). مثال: لو `puncture` نادر، نوزّعه أول عشان val/test ياخدوا 15% منه، بدل ما يضيع بالصدفة.

**ليه group-aware.** لو وزّعنا الصور واحدة واحدة هنفصل المكررات على splits مختلفة (leakage). فبنعتبر الـ **group** هو الوحدة ونوزّعه كله مرة واحدة، ونوازن بـ vector تجميعي للـ group.

**ليه ننسخ Drive → /content.** Drive مربوط كـ network filesystem: كل ملف صغير = طلب شبكة (بطيء جدًا لـ 14k ملف) وممكن يـ throttle. ملف zip واحد كبير = قراءة تسلسلية سريعة، وبعد الفك القراءة من SSD المحلي لـ Colab أسرع بكتير. بنكتب النتايج المهمة على Drive عشان متضيعش لو الـ session قفلت.

**Background images.** صور من غير أي objects (label فاضي) بتعلّم الموديل إن مفيش ضرر = مفيش detection، بتقلل الـ false positives. مفيش واحدة في الداتا دي.

---

## 7) أسئلة متوقعة في المناقشة + إجاباتها

1. **ليه merge الـ train والـ validation الأصليين وتعيد التقسيم؟** لأن الـ split الأصلي فيه leakage (73 duplicate group عابر الاتنين في الـ scan المحلي) ومش مضمون إنه موزّع الـ classes صح. بنعمل pool واحد ونقسّم بنفسنا بـ stratification وgroup awareness، وبنحتفظ بالـ `origin` للمتابعة.
2. **إزاي ضمنت إن مفيش تسريب بين train و test؟** SHA-256 للنسخ المطابقة + pHash Hamming ≤5 للشبيهة، union-find لتجميعها، التقسيم على مستوى الـ group، وبعدين `validate_export` بيعيد الفحص من الملفات المصدّرة (SHA-256 للملفات نفسها + الـ groups). النتيجة: 0 leaks.
3. **ليه threshold 5 للـ pHash؟** قيمة شائعة في الأدبيات لـ 64-bit hash (تقريبًا نفس الصورة)؛ بيحافظ على false positives قليلة. 6–10 بنسجلها للمراجعة بدل ما نخمّن. (الـ threshold ده من القرارات المتفق عليها؛ ما عملتش tuning عليه.)
4. **ليه 5px tolerance وإزاي اتحدّد؟** متفق عليه في الـ spec: overshoot صغير من الـ annotator يتصلّح بأمان، أكبر منه ممكن يبقى غلط حقيقي. في الداتا الحقيقية 1,335 clip و253 مراجعة (النصف تقريبًا بين 6 و10px).
5. **ليه استبعدت الصورة كلها لما region واحدة بس محتاجة مراجعة؟** قرار اتأكد من المستخدم (وهو خارج حرف الـ spec): إبقاء الصورة بدون الـ box معناه ضرر حقيقي يتعلّم كـ background. التكلفة 249 صورة (1.8%)؛ والخيار قابل للتغيير بـ `partial_image_policy: keep_image`. (المستخدم أكّد القرار. الصور المستبعدة متنسخة في `quarantine/` للمراجعة.)
6. **ليه كتبت iterative stratification بنفسك؟** المكتبة بتتعامل مع عناصر بوزن واحد وlabels ثنائية؛ إحنا عندنا groups بأوزان وcounts. كمان أضفت refinement لأن الـ greedy لوحده سابني على 66.8% صور في train. النتيجة على الداتا الكاملة: ≤0.02 نقطة انحراف للـ instances و69.99/15.01/15.00 للصور.
7. **إيه الفرق بين SHA-256 و pHash ولمين محتاجين الاتنين؟** SHA بيلقط النسخ المطابقة بالبايت بس؛ pHash بيلقط نفس الصورة بعد ضغط/resize/تعديل بسيط. محتاجين الاتنين لأن المكررات في الواقع مش دايمًا byte-identical (في الداتا: 233 group من 248 SHA مختلف).
8. **إيه اللي ممكن يبوظ الـ labels من غير ما نلاحظ؟** الأبعاد المفترضة (قرأنا الحقيقية)، EXIF rotation (قسناه: صفر حالات)، صور تالفة (16 اكتشفناهم بالـ full decode)، وclasses بإملاء مختلف (strict check).
9. **ليه data.yaml فيه path مطلق؟** لأن Ultralytics بيحل النسبي نسبةً لـ datasets_dir مش مكان الملف. بنعيد توليده (`write_data_yaml`) بعد أي unzip لمسار مختلف.
10. **إزاي تعرف إن التقسيم مش مجرد صدفة وإنه reproducible؟** seed 42، ترتيب ثابت (ids الـ groups بأصغر اسم صورة)، و`split_manifest.csv` بيتحفظ. وبناءً على نسب الـ classes بعد التقسيم (الجدول فوق).

---

## 8) حاجات لسه مفتوحة

- ✅ **اتحسمت (قرار المستخدم):** استبعاد الصورة كلها لو فيها box في manual_review (249 صورة)، واستبعاد الـ 16 صورة التالفة. الاتنين متنسخين لـ `quarantine/` (مفيش حذف).
- **مراجعة بشرية لسه ممكنة:** 253 region في `manual_review.csv` (+overlays) — لو اتصلحوا يتعمل re-run (= dataset جديدة بقرار مسجّل). الـ 16 صورة التالفة ممكن تتصلّح بـ `LOAD_TRUNCATED_IMAGES` لو حبّينا نرجّعهم (دلوقتي مستبعدين).
- **أرقام Colab الكاملة:** لسه — ⏳ تتملى بعد التشغيل. الأرقام اللي فوق عن الـ `full local export` هي المتوقعة. الاختلاف المحتمل: نسخة PIL/imagehash على Colab ممكن تغيّر pHash بشكل طفيف فالـ groups تتغير شوية.
- **`borderline_overrides.csv`** (قرارات الفحص البصري لـ 158 زوج) لازم يتـupload مع المشروع على Drive (جذر `car_damage_project/`) — لو مش موجود الـ notebook هيشتغل بالـ metrics الآلية بس (وبالـ metrics دي بس الأزواج `uncertain` مش بتتدمج، و`duplicate` الآلي بس هو اللي بيتدمج) وده أقل دقة (انظر Task 9).
- الـ duplicate groups الأصلية (SHA-256 + pHash ≤5) ما اتراجعتش بصريًا بالكامل (اتراجع بصريًا الـ 158 borderline بس؛ ولاحظت في الـ sheets إن أزواج pHash ≤5 المسطحة/البيضاء ممكن تكون false positives — محتاج عينة مراجعة لو عاوزين دقة أعلى).
- **ملحوظة للفريق:** الـ boxes صغيرة جدًا أو الـ classes imbalance (scratch ≈ 40% من الـ instances، puncture/broken_glass ≈ 6%) — ده شغل Essa، بس الـ split محافظ على النسب.
- ملحوظة: `_local/dataset` و`_local/data_work` (اللي الباقي بيجرّبوا عليهم) متولّدين من نسخة الـ pipeline **قبل** الجولة التانية؛ النسخة الجديدة للعينة في `_local/hady_sample_run/` (ما استبدلتش القديمة من غير إذن).
- الـ sample محليًا فيه صورتين تالفتين عن قصد (حقيقيتين، من العشوائي) فالـ export فيها 191 صورة مش 200.


### 📊 نتيجة تلقائية — Task 1 - inventory (images/records/regions per original split)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:48

| origin   | annotation_file       | image_folder          |   images_on_disk |   records |   regions |   records_without_regions |
|:---------|:----------------------|:----------------------|-----------------:|----------:|----------:|--------------------------:|
| train    | 0Train_via_annos.json | image/image           |            11621 |     11621 |     30046 |                         0 |
| val      | 0Val_via_annos.json   | validation/validation |             2324 |      2324 |      6035 |                         0 |
| TOTAL    |                       |                       |            13945 |     13945 |     36081 |                         0 |


### 📊 نتيجة تلقائية — Task 1 - regions per source class name (و الاسم النهائي)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:48

| class_src   | final_name   |   train |   val |   total |
|:------------|:-------------|--------:|------:|--------:|
| be_den      | broken_lamp  |    2324 |   458 |    2782 |
| mat_bo_phan | missing_part |    2370 |   448 |    2818 |
| mop_lom     | dent         |    4709 |   972 |    5681 |
| rach        | torn         |    4546 |   963 |    5509 |
| thung       | puncture     |    2006 |   417 |    2423 |
| tray_son    | scratch      |   12267 |  2380 |   14647 |
| vo_kinh     | broken_glass |    1824 |   397 |    2221 |


### 📊 نتيجة تلقائية — Task 2 - matching report
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:48

- **records without image**: 0
- **images without record**: 0
- **records with zero regions**: 0
- **parse problems**: 0
- **all classes known (strict check passed)**: True


### 📊 نتيجة تلقائية — Task 3 - image facts
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

- **images_scanned**: 13945
- **unreadable**: 16
- **distinct_sizes**: 69
- **exif_orientation_not_1**: 0


### 📊 نتيجة تلقائية — Task 3 - cleaning summary
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

- **regions parsed**: 36081
- **boxes kept (valid)**: 35795
- **clipped (overflow <= 5px)**: 1335
- **manual review (overflow > 5px)**: 253
- **excluded regions (all reasons)**: 286


### 📊 نتيجة تلقائية — Task 3 - excluded regions by reason
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

| reason                                                                  |   count |
|:------------------------------------------------------------------------|--------:|
| overflow Npx > Npx tolerance -> manual_review (excluded until reviewed) |     253 |
| image_unreadable_or_missing                                             |      32 |
| zero_or_negative_size (width or height <= 0)                            |       1 |


### 📊 نتيجة تلقائية — Task 3 - correction_log (first 10 rows)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

| image                          | origin   |   region_idx |   class_id | class_name   | old_coords       | new_coords       | reason                                                   |
|:-------------------------------|:---------|-------------:|-----------:|:-------------|:-----------------|:-----------------|:---------------------------------------------------------|
| 01012020_172204image891741.jpg | train    |            0 |          1 | missing_part | -1,0,799,551     | 0,0,799,551      | clipped to image bounds (800x600); overflow 1px <= 5px   |
| 01042020_091440image496933.jpg | train    |            0 |          6 | broken_glass | -1,-1,801,480    | 0,0,800,480      | clipped to image bounds (800x600); overflow 1px <= 5px   |
| 01102020_083411image919264.jpg | train    |            0 |          3 | torn         | 2,109,2018,572   | 2,109,2016,572   | clipped to image bounds (2016x1512); overflow 2px <= 5px |
| 01102020_111014image486727.jpg | train    |            0 |          6 | broken_glass | -3,0,1631,992    | 0,0,1631,992     | clipped to image bounds (1632x1224); overflow 3px <= 5px |
| 01102020_111019image24047.jpg  | train    |            0 |          6 | broken_glass | 0,0,1634,995     | 0,0,1632,995     | clipped to image bounds (1632x1224); overflow 2px <= 5px |
| 01102020_111038image291215.jpg | train    |            0 |          6 | broken_glass | 0,0,1635,1103    | 0,0,1632,1103    | clipped to image bounds (1632x1224); overflow 3px <= 5px |
| 01102020_135257image420525.jpg | train    |            0 |          6 | broken_glass | 175,0,1066,604   | 175,0,1066,600   | clipped to image bounds (1066x600); overflow 4px <= 5px  |
| 01102020_144508image667829.jpg | train    |            1 |          5 | scratch      | 767,47,1632,1228 | 767,47,1632,1224 | clipped to image bounds (1632x1224); overflow 4px <= 5px |
| 01122020_121433image741955.jpg | train    |            0 |          6 | broken_glass | 1,134,2014,1515  | 1,134,2014,1512  | clipped to image bounds (2016x1512); overflow 3px <= 5px |
| 01122020_121436image945422.jpg | train    |            0 |          6 | broken_glass | 6,121,2017,1512  | 6,121,2016,1512  | clipped to image bounds (2016x1512); overflow 1px <= 5px |


### 📊 نتيجة تلقائية — Task 3 - manual_review (first 10 rows)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

| image                          | origin   |   region_idx |   class_id | class_name   |   img_w |   img_h |   overflow_px | worst_side   | overlay_path                                               |
|:-------------------------------|:---------|-------------:|-----------:|:-------------|--------:|--------:|--------------:|:-------------|:-----------------------------------------------------------|
| 01112020_083504image543142.jpg | train    |            0 |          6 | broken_glass |     800 |     600 |            23 | bottom       | reports/review_overlays/01112020_083504image543142__r0.jpg |
| 01122020_140013image373208.jpg | train    |            0 |          6 | broken_glass |    2016 |    1512 |             8 | bottom       | reports/review_overlays/01122020_140013image373208__r0.jpg |
| 02012020_082207image848173.jpg | train    |            1 |          5 | scratch      |     800 |     600 |             6 | bottom       | reports/review_overlays/02012020_082207image848173__r1.jpg |
| 02012020_090754image179072.jpg | train    |            0 |          5 | scratch      |    2016 |    1512 |             9 | right        | reports/review_overlays/02012020_090754image179072__r0.jpg |
| 02012020_163941image222316.jpg | train    |            0 |          3 | torn         |    2016 |    1512 |             6 | right        | reports/review_overlays/02012020_163941image222316__r0.jpg |
| 02102020_163316image595193.jpg | train    |            2 |          3 | torn         |    1632 |    1224 |             8 | bottom       | reports/review_overlays/02102020_163316image595193__r2.jpg |
| 02112020_145312image966603.jpg | train    |            0 |          6 | broken_glass |    2016 |    1512 |            36 | right        | reports/review_overlays/02112020_145312image966603__r0.jpg |
| 03012020_081816image769956.jpg | train    |            0 |          5 | scratch      |    2016 |    1512 |             7 | right        | reports/review_overlays/03012020_081816image769956__r0.jpg |
| 03012020_084016image298240.jpg | train    |            1 |          5 | scratch      |    2016 |    1512 |             6 | bottom       | reports/review_overlays/03012020_084016image298240__r1.jpg |
| 03012020_084037image905021.jpg | train    |            0 |          5 | scratch      |    2016 |    1512 |            17 | right        | reports/review_overlays/03012020_084037image905021__r0.jpg |


### 📊 نتيجة تلقائية — Task 4 - duplicate detection stats (بعد دمج الـ borderline اللي اتأكد إنه duplicate)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

- **images_hashed**: 13929
- **groups_total**: 13607
- **singleton_groups**: 13293
- **multi_image_groups**: 314
- **images_in_multi_groups**: 636
- **largest_group**: 4
- **exact_edges**: 18
- **near_edges_non_exact**: 237
- **borderline_pairs_6_10**: 158
- **borderline_pairs_merged_after_review**: 74
- **borderline_pairs_not_already_grouped**: 84
- **groups_spanning_train_and_val**: 97
- **group_size_histogram**: {1: 13293, 2: 307, 3: 6, 4: 1}


### 📊 نتيجة تلقائية — Task 4 - stats BEFORE borderline merge
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

- **images_hashed**: 13929
- **groups_total**: 13678
- **singleton_groups**: 13430
- **multi_image_groups**: 248
- **images_in_multi_groups**: 499
- **largest_group**: 4
- **exact_edges**: 18
- **near_edges_non_exact**: 237
- **borderline_pairs_6_10**: 158
- **borderline_pairs_merged_after_review**: 0
- **borderline_pairs_not_already_grouped**: 158
- **groups_spanning_train_and_val**: 73


### 📊 نتيجة تلقائية — Task 4 - borderline review verdicts (6..10 Hamming)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

|   hamming | verdict       |   pairs |
|----------:|:--------------|--------:|
|         6 | duplicate     |      12 |
|         6 | not_duplicate |       3 |
|         8 | duplicate     |      14 |
|         8 | not_duplicate |      12 |
|        10 | duplicate     |      48 |
|        10 | not_duplicate |      69 |


### 📊 نتيجة تلقائية — Task 4 - borderline review (first 15 rows)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

| image_a                                             |   hamming |   ssim |   phash256_norm |   orb_inliers |   orb_ratio | same_aspect   | auto_verdict   | verdict       | method                   | note                                                                    |
|:----------------------------------------------------|----------:|-------:|----------------:|--------------:|------------:|:--------------|:---------------|:--------------|:-------------------------|:------------------------------------------------------------------------|
| 02012020_100024image324498.jpg                      |         6 |  0.856 |           0.469 |             0 |       0     | True          | duplicate      | not_duplicate | manual_visual (override) | different car/panel/damage or different view [overrides auto=duplicate] |
| 06012020_084903image53938.jpg                       |         6 |  0.675 |           0.336 |           182 |       0.245 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 06012020_095210image541631.jpg                      |         6 |  0.545 |           0.203 |           495 |       0.505 | True          | duplicate      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 06012020_163531image746978.jpg                      |         6 |  0.792 |           0.234 |            60 |       0.18  | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 08012020_110243image732781.jpg                      |         6 |  0.429 |           0.227 |            13 |       0.015 | True          | not_duplicate  | not_duplicate | manual_visual (override) | different car/panel/damage or different view                            |
| 11012020_085639image798966.jpg                      |         6 |  0.514 |           0.109 |           411 |       0.411 | True          | duplicate      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 13012020_093546image980952.jpg                      |         6 |  0.626 |           0.219 |             6 |       0.009 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 13012020_103438image172499.jpg                      |         6 |  0.524 |           0.359 |           523 |       0.523 | True          | duplicate      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 15012020_094252image391373.jpg                      |         6 |  0.588 |           0.328 |           206 |       0.212 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 15012020_144620image992329.jpg                      |         6 |  0.865 |           0.32  |             0 |       0     | True          | duplicate      | not_duplicate | manual_visual (override) | different car/panel/damage or different view [overrides auto=duplicate] |
| 17012020_162407image735084.jpg                      |         6 |  0.608 |           0.359 |           139 |       0.227 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 17112020_100846image756728.jpg                      |         6 |  0.371 |           0.195 |           266 |       0.266 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 17112020_100846image756728.jpg                      |         6 |  0.318 |           0.281 |           202 |       0.202 | True          | uncertain      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| 20012020_093130image472857.jpg                      |         6 |  0.356 |           0.25  |           595 |       0.595 | True          | duplicate      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |
| z1693488015600_3b5e8d1ba0ab09ac8d06c0d769bd0fb1.jpg |         6 |  0.521 |           0.102 |           707 |       0.707 | True          | duplicate      | duplicate     | manual_visual (override) | same scene/burst: same damage+framing, small camera shift               |


### 📊 نتيجة تلقائية — Task 4 - largest duplicate groups (top 10)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:53

| duplicate_group_id   |   size | origins   |   n_unique_sha256 |
|:---------------------|-------:|:----------|------------------:|
| G13116               |      4 | train     |                 2 |
| G13131               |      3 | train+val |                 2 |
| G06524               |      3 | train+val |                 3 |
| G09243               |      3 | train+val |                 3 |
| G04233               |      3 | train+val |                 3 |
| G03472               |      3 | train     |                 3 |
| G05248               |      3 | train+val |                 2 |
| G13117               |      2 | train+val |                 2 |
| G13132               |      2 | train     |                 2 |
| G13119               |      2 | train     |                 2 |


### 📊 نتيجة تلقائية — Task 5 - pool decisions
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| decision   | reason                                                                                                            |   images |
|:-----------|:------------------------------------------------------------------------------------------------------------------|---------:|
| exclude    | broken_jpeg: image unreadable (OSError: broken data stream when reading image file)                               |       10 |
| exclude    | broken_jpeg: image unreadable (OSError: image file is truncated (0 bytes not processed))                          |        4 |
| exclude    | broken_jpeg: image unreadable (OSError: image file is truncated (21 bytes not processed))                         |        1 |
| exclude    | broken_jpeg: image unreadable (OSError: image file is truncated (83 bytes not processed))                         |        1 |
| exclude    | manual_review_box: region(s) 0 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |      149 |
| exclude    | manual_review_box: region(s) 0,1 overflow > tolerance; whole image held out until reviewed (partial_image_policy) |        1 |
| exclude    | manual_review_box: region(s) 1 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |       53 |
| exclude    | manual_review_box: region(s) 1,2 overflow > tolerance; whole image held out until reviewed (partial_image_policy) |        1 |
| exclude    | manual_review_box: region(s) 2 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |       19 |
| exclude    | manual_review_box: region(s) 2,3 overflow > tolerance; whole image held out until reviewed (partial_image_policy) |        2 |
| exclude    | manual_review_box: region(s) 3 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |       13 |
| exclude    | manual_review_box: region(s) 4 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |        6 |
| exclude    | manual_review_box: region(s) 5 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |        3 |
| exclude    | manual_review_box: region(s) 6 overflow > tolerance; whole image held out until reviewed (partial_image_policy)   |        2 |
| keep       |                                                                                                                   |    13679 |
| keep       | 1 invalid region(s) dropped, 1 valid kept                                                                         |        1 |


### 📊 نتيجة تلقائية — Task 5 - quarantine (نسخ الصور المستبعدة، الأصل ما اتلمسش)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| reason_code       |   images |
|:------------------|---------:|
| broken_jpeg       |       16 |
| manual_review_box |      249 |


### 📊 نتيجة تلقائية — Task 5 - quarantine location
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

- **quarantine_dir**: /content/drive/MyDrive/car_damage_project/data_work/quarantine
- **images copied**: 265
- **all copies size-verified**: True


### 📊 نتيجة تلقائية — Task 5 - split sizes
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| split   |   images |   groups |   boxes |   images_% |   boxes_% |
|:--------|---------:|---------:|--------:|-----------:|----------:|
| train   |     9576 |     9266 |   24787 |      70    |     70    |
| val     |     2050 |     2047 |    5314 |      14.99 |     15.01 |
| test    |     2054 |     2050 |    5309 |      15.01 |     14.99 |


### 📊 نتيجة تلقائية — Task 5 - instances per class per split
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| class_name   |   train |   val |   test |   total |
|:-------------|--------:|------:|-------:|--------:|
| broken_lamp  |    1925 |   413 |    412 |    2750 |
| missing_part |    1938 |   415 |    415 |    2768 |
| dent         |    3900 |   836 |    836 |    5572 |
| torn         |    3789 |   812 |    812 |    5413 |
| puncture     |    1680 |   360 |    360 |    2400 |
| scratch      |   10065 |  2159 |   2155 |   14379 |
| broken_glass |    1490 |   319 |    319 |    2128 |


### 📊 نتيجة تلقائية — Task 5 - % of each class's instances per split (target 70/15/15)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| class_name   |   train |   val |   test |
|:-------------|--------:|------:|-------:|
| broken_lamp  |   70    | 15.02 |  14.98 |
| missing_part |   70.01 | 14.99 |  14.99 |
| dent         |   69.99 | 15    |  15    |
| torn         |   70    | 15    |  15    |
| puncture     |   70    | 15    |  15    |
| scratch      |   70    | 15.01 |  14.99 |
| broken_glass |   70.02 | 14.99 |  14.99 |


### 📊 نتيجة تلقائية — Task 5 - % of each class's IMAGES per split
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

| class_name   |   train |   val |   test |
|:-------------|--------:|------:|-------:|
| broken_lamp  |   66.98 | 16.66 |  16.36 |
| missing_part |   67.4  | 16.2  |  16.4  |
| dent         |   70.06 | 15.12 |  14.82 |
| torn         |   67.5  | 15.92 |  16.58 |
| puncture     |   62.96 | 18.74 |  18.31 |
| scratch      |   68.64 | 15.27 |  16.09 |
| broken_glass |   69.34 | 15.48 |  15.18 |


### 📊 نتيجة تلقائية — Task 5 - worst deviation from 70/15/15
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

- **max_abs_deviation_instances_pct_points**: 0.019999999999999574
- **worst_class**: broken_lamp
- **target_pct**: {'train': 70.0, 'val': 15.0, 'test': 15.0}


### 📊 نتيجة تلقائية — Task 6 - export
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

- **dataset_dir**: /content/dataset
- **images copied**: 13680


### 📊 نتيجة تلقائية — Task 6 - data.yaml
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:54

```yaml
path: /content/dataset
train: images/train
val: images/val
test: images/test
nc: 7
names:
  0: broken_lamp
  1: missing_part
  2: dent
  3: torn
  4: puncture
  5: scratch
  6: broken_glass
```


### 📊 نتيجة تلقائية — Task 7 - final_validation_report (checks run on exported files)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:56

| check                                                             | status   |   n_checked |   n_failed | details                                                     |
|:------------------------------------------------------------------|:---------|------------:|-----------:|:------------------------------------------------------------|
| data.yaml loads, names==class_mapping, path/splits valid          | PASS     |           1 |          0 |                                                             |
| export is non-empty in all 3 splits                               | PASS     |       13680 |          0 | images per split={'train': 9576, 'val': 2050, 'test': 2054} |
| every image opens (verify + full decode)                          | PASS     |       13680 |          0 |                                                             |
| every image has a label with the same stem (and no orphan labels) | PASS     |       13680 |          0 |                                                             |
| every label row has exactly 5 fields (numeric)                    | PASS     |       35410 |          0 |                                                             |
| class ids are integers in 0..6                                    | PASS     |       35410 |          0 |                                                             |
| xc,yc,w,h all in (0,1]                                            | PASS     |       35410 |          0 |                                                             |
| box edges stay inside image (xc±w/2, yc±h/2 in [0,1])             | PASS     |       35410 |          0 |                                                             |
| INFO label files with zero rows (background images)               | INFO     |       13680 |          0 | 0 empty label files                                         |
| no image (by filename) appears in two splits / twice              | PASS     |       13680 |          0 |                                                             |
| no byte-identical image (SHA-256 of exported files) across splits | PASS     |       13680 |          0 |                                                             |
| no duplicate group spans two splits                               | PASS     |       13680 |          0 |                                                             |
| split_manifest.csv matches exported folders exactly               | PASS     |       13680 |          0 |                                                             |
| label row counts == boxes_clean.csv per image                     | PASS     |       13680 |          0 |                                                             |


### 📊 نتيجة تلقائية — Task 8 - dataset.zip
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:57

- **zip_path**: /content/drive/MyDrive/car_damage_project/dataset.zip
- **files**: 27361
- **size_mb**: 2268.67
- **testzip_first_bad**: None


### 📊 نتيجة تلقائية — Final - export contract (frozen dataset)
> المصدر: **FULL RUN (Colab)** — 2026-11-26 09:57

- **dataset_dir**: /content/dataset
- **dataset_zip**: /content/drive/MyDrive/car_damage_project/dataset.zip
- **layout**: images/{train,val,test}/*.jpg + labels/{train,val,test}/*.txt + data.yaml (root of zip)
- **label format**: class_id x_center y_center width height (6 decimals, normalized)
- **names**: {0: 'broken_lamp', 1: 'missing_part', 2: 'dent', 3: 'torn', 4: 'puncture', 5: 'scratch', 6: 'broken_glass'}
- **data_work files**: class_mapping.json, split_manifest.csv, duplicate_groups.csv, correction_log.csv, exclusion_log.csv, manual_review.csv, final_validation_report.csv, boxes_clean.csv, borderline_review.csv, quarantine_manifest.csv (+ quarantine/ copies)
