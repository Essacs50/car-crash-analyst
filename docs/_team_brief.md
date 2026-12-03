# Team brief (coordinator → all members)

Full spec: `C:\Users\EssaA\OneDrive\Desktop\claude_code_prompt_car_damage.md` — **اقراه كله الأول** (خصوصًا sections 0, 1, 3 وجزء عضوك في section 2).

Project root (local): `D:\رواد\T c 1\car_damage_project\`  — الاسم فيه حروف عربي في المسار الأب؛ استخدم pathlib/`encoding="utf-8"` وشغّل بايثون بـ `python -X utf8`. لو أداة فشلت بسبب المسار، انسخ للـ scratchpad.
Original data (READ ONLY — never modify): `D:\رواد\T c 1\archive`. تجاهل `dataset and coco` و `dataset and sod` لو ظهروا.

## Already built by the coordinator (don't rewrite; extend only if you must, and log it)
- `config.yaml` — `colab:` و `local:` sections. كل المسارات منها. (لو محتاج مفتاح جديد ضيفه تحت القسمين وسجّل ده.)
- `src/common.py` — `load_config(mode)`, `set_seed`, `class_names(cfg)`, `source_to_id(cfg)`, `print_env()`, `require_gpu()`, `ensure_dir()`.
- `src/logger.py` — `configure(cfg, sample_n)`, `log_result(member, section, text_or_table)`.

## Notebook cell-1 pattern (every notebook)
Detect Colab → mount Drive → `pip install` → `sys.path.insert(0, f"{ROOT}/src")` → `cfg = load_config()` → `set_seed(42)` → `print_env()` → `logger.configure(cfg)`.
Notebooks must also run **locally** (mode auto-detected = local; Drive mount skipped) so the coordinator can execute them end-to-end with `nbclient`/`jupyter nbconvert --execute` on the small sample. Keep logic in `src/*.py`; notebooks are thin: import + call + show + `log_result`.
Local sample archive: `_local/sample_archive/` (same structure as the real archive; built by `src/sample.py` from Hady, ~200 images).

## Data contract (frozen dataset, produced by Hady)
```
<dataset_dir>/images/{train,val,test}/*.jpg
<dataset_dir>/labels/{train,val,test}/*.txt     # class_id xc yc w h (6 decimals, normalized)
<dataset_dir>/data.yaml                          # path: <dataset_dir> ; train/val/test: images/<split> ; names: {0..6}
<data_work>/class_mapping.json, split_manifest.csv (image,split,duplicate_group_id), duplicate_groups.csv,
            correction_log.csv, exclusion_log.csv, manual_review.csv, final_validation_report.csv, boxes_clean.csv
```
Final names: 0 broken_lamp, 1 missing_part, 2 dent, 3 torn, 4 puncture, 5 scratch, 6 broken_glass.

## Logging (most important)
- Your log file: `docs/<NN>_<Name>_LOG.md` (REAL docs folder, in the project root). Write it **while working**: after each task append the section (Arabic Egyptian explanation; English for technical terms/code/files). Required structure: see spec section 3 (الهدف, المدخلات, per-task: عملت إيه / ليه / عملته إزاي / القرارات / النتيجة / مشاكل قابلتني, الملفات, إزاي تعيد الشغل, مفاهيم, أسئلة المناقشة, حاجات مفتوحة).
- Results from your **local sample test** go in النتيجة labelled `local sample test (N images)`. Full-run numbers: `⏳ يتملى تلقائيًا بعد تشغيل النوتبوك على Colab`. NEVER invent numbers.
- Notebooks call `log_result(...)` after important cells. In local mode they write to `_local/docs/` (so they don't pollute the real log); on Colab to `docs/` on Drive. Copy the real local-sample numbers into your real log by hand, labelled.
- Log every bug/mistake and how you fixed it. Skip nothing.

## Rules
- Never modify the source data. Ask the coordinator (return a question in your final report) before deleting files, deploying anything or making a decision not covered by the spec.
- Never claim a full training/evaluation ran. Your final report to the coordinator: files created, what you tested locally (with real command outputs summarized), open issues, anything you need from other members.
