# AI Car Crash Analyst

A web app where you upload a car photo and a **YOLO11** object detector marks every damaged region with its **class**
and **confidence**. Built by a 4-person team as a Google-Colab-first project: data engineering -> data analysis ->
training -> evaluation -> Gradio app.

| Damage classes (final names) | `broken_lamp`, `missing_part`, `dent`, `torn`, `puncture`, `scratch`, `broken_glass` |
|---|---|
| Task | object **detection** (YOLO11). Segmentation (YOLO11-seg from the polygons) is an optional upgrade only if time allows |
| Source data | ~13.9k images / ~36k polygon regions / 7 classes (Vietnamese class names mapped to English, see `config.yaml`) |
| Heavy work runs on | Google Colab (T4 GPU); everything is also smoke-tested locally on a small sample |

> **Honest status:** the code, notebooks and the app are written and were tested locally on small samples
> (and the app with the stock `yolo11n.pt`). **No full training or full evaluation has been run yet** - every result
> in the table below is a placeholder until the notebooks are run on Colab. The notebooks fill the numbers in by
> themselves (`src/logger.py -> log_result`).

## Architecture

```
archive.zip (raw, read-only)
   |  01_Hady_Data_Engineering   : polygons -> clean boxes -> duplicate-aware stratified 70/15/15 split -> YOLO dataset
   v
dataset.zip  (images/ labels/ data.yaml)   <- frozen after Hady
   |                         |
   | 02A_Essa_Data_Analysis   | 03_Omar_Training  : yolo11 baseline + one-change-at-a-time experiments (val metrics only)
   |  -> insights_for_training|        -> models/best.pt
   +-------------------------->        |
                                        v
                         02B_Essa_Model_Evaluation : per-class P/R/mAP, confusion matrix, FP/FN, test set ONCE
                                        |
                                        v
                         04_Saudi_App : app/app.py (Gradio) + app/inference.py  -> public demo link / Hugging Face Space
```

## Folder tree (project root = `MyDrive/car_damage_project/` on Drive)

```
car_damage_project/
├── README.md                 <- this file
├── config.yaml               <- the ONLY place for paths/settings (colab: and local: sections)
├── raw/archive.zip           <- you upload this (not in git)
├── src/                      <- shared code (common.py, logger.py, Hady's data modules, ...)
├── notebooks/
│   ├── 01_Hady_Data_Engineering.ipynb
│   ├── 02A_Essa_Data_Analysis.ipynb
│   ├── 03_Omar_Training.ipynb
│   ├── 02B_Essa_Model_Evaluation.ipynb
│   ├── 04_Saudi_App.ipynb
│   └── _build_04_saudi_app.py   <- generator of the app notebook (nbformat)
├── app/
│   ├── app.py                <- Gradio UI (Colab share=True / HF Spaces as-is)
│   ├── inference.py          <- all logic: model resolution, validation, predict, benchmark (no UI)
│   ├── test_suite.py         <- final test categories used by the notebook
│   ├── test_app.py           <- unit tests of inference.py (run without a UI)
│   ├── requirements.txt      <- CPU-friendly deps for HF Spaces
│   └── app_config.json       <- optional: model_path / conf / iou / imgsz
├── data_work/                <- manifests + logs of the data pipeline (CSV)
├── dataset.zip               <- frozen YOLO dataset (created by notebook 01)
├── runs/                     <- YOLO training runs (on Drive, resumable)
├── models/best.pt            <- selected by validation metrics (created by notebook 03)
├── reports/{csv,charts}/     <- tables and figures (app tests: csv/app_tests.csv, charts/app_tests/)
└── docs/
    ├── PROJECT_LOG.md  01_Hady_LOG.md  02_Essa_LOG.md  03_Omar_LOG.md  04_Saudi_LOG.md   <- study logs (Arabic)
    ├── HOW_TO_RUN_ON_COLAB.md
    └── HF_SPACES_DEPLOY.md
```

(Some files above belong to other team members and are created when their part is delivered.)

## Quick start on Colab (in this order)

1. Upload the whole `car_damage_project/` folder to `MyDrive/` and the dataset as `MyDrive/car_damage_project/raw/archive.zip`.
2. Open each notebook with *Open with -> Google Colab* and **Run all**, in order:

| # | Notebook | Runtime | Output |
|---|---|---|---|
| 1 | `01_Hady_Data_Engineering` | CPU | `dataset.zip`, `data_work/*.csv` |
| 2 | `02A_Essa_Data_Analysis` | CPU | `reports/`, `reports/insights_for_training.md` |
| 3 | `03_Omar_Training` | **T4 GPU** | `runs/`, `models/best.pt`, `reports/csv/experiments.csv` |
| 4 | `02B_Essa_Model_Evaluation` | **T4 GPU** | per-class metrics, confusion matrix, FP/FN images |
| 5 | `04_Saudi_App` | T4 GPU (CPU also works) | public `*.gradio.live` demo link, `reports/csv/app_tests.csv`, `app_benchmark.csv` |

Each notebook starts with the same cell: mount Drive, `pip install`, load `config.yaml`, seed 42, print versions + GPU.
If Colab disconnects during training, use the *resume* cell in notebook 03. Details: `docs/HOW_TO_RUN_ON_COLAB.md`.

### Run the app by itself

```bash
pip install ultralytics gradio pillow pandas          # + torch
python app/app.py                  # http://127.0.0.1:7860
python app/app.py --share          # public link (Colab)
CAR_DAMAGE_MODEL=/path/to/best.pt python app/app.py
python app/test_app.py             # 17 tests of the inference logic (no UI)
```

Model lookup order: env var `CAR_DAMAGE_MODEL` -> `model_path` in `app/app_config.json` -> `best.pt` next to `app.py` /
`app/models/` / `models/` -> **fallback to stock `yolo11n.pt` with a visible "demo model - not trained on car damage" banner**.
Deploying to Hugging Face Spaces: `docs/HF_SPACES_DEPLOY.md` (nothing has been deployed).

## Results

All values are filled in by the notebooks after the Colab run. Nothing below has been measured yet.

| Item | Value |
|---|---|
| Dataset after cleaning (images / boxes per split) | ⏳ filled by notebook 01 |
| Baseline `yolo11s`, imgsz 640 - val mAP@50 / mAP@50-95 | ⏳ filled by notebook 03 |
| Best model (name, val mAP@50 / mAP@50-95) | ⏳ filled by notebooks 03 / 02B |
| Test set (evaluated once) mAP@50 / mAP@50-95 | ⏳ filled by notebook 02B |
| Per-class weakest / strongest class | ⏳ filled by notebook 02B |
| App inference time, T4 GPU / CPU (ms per image) | ⏳ filled by notebook 04 on Colab (local CPU with the stock demo model: see `docs/04_Saudi_LOG.md`) |
| App test suite (unseen / multi-damage / no-damage / dark) | ⏳ filled by notebook 04 with the real model |

## Limitations (read before trusting any number)

- **No trained model has been evaluated yet.** The app was only run with the stock COCO `yolo11n.pt`; its boxes are not damage detections.
- Annotations were polygons converted to boxes; the box of a thin diagonal scratch is mostly empty background. Expect lower mAP on `scratch` than a segmentation model would give.
- Class imbalance and tiny damages are expected (see Essa's analysis); the final per-class results will show it.
- Boxes that overflow the image by more than 5 px are excluded and listed in `data_work/manual_review.csv` until a human reviews them.
- Near-duplicate detection (pHash) groups images so they cannot leak across splits, but borderline pairs (Hamming 6-10) are only listed, not merged.
- The model sees a photo, not a car: it does not estimate repair cost, severity, or which part of the car it is, and it can fire on dirt, reflections or stickers.
- "No damage detected" means *nothing above the confidence threshold*, not a guarantee the car is undamaged.
- The dataset licence/usage terms were not checked by the team - check before publishing the model or a public demo.
- Nothing is deployed. The Hugging Face Spaces guide has not been executed.

## Where to learn what was done and why

Each member keeps a study log in `docs/` (Egyptian Arabic, technical terms in English): goal, inputs, every task
(what / why / how / decisions / results / problems), output files, how to rerun, concepts, supervisor Q&A, open items.
The app part is `docs/04_Saudi_LOG.md`.
