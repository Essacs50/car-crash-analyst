# AI Car Crash Analyst

Upload a photo of a damaged car. A YOLO11 object detector draws a box around each damaged region and shows the damage class and a confidence score.

Graduation project, Team ID 217.

- Live demo (Hugging Face Space): https://huggingface.co/spaces/Essacs50/car-crash-analyst
- Source code: https://github.com/Essacs50/car-crash-analyst
- Direct page: https://essacs50-car-crash-analyst.static.hf.space/

The live demo is a static Hugging Face Space. The model runs in the browser as a single ONNX file (about 19 MB), so there is no Python server and your photo stays on your device. It has a dark navy design. The Gradio app in `app/` is an alternative that runs the PyTorch weights (`models/best.pt`) locally or on Colab.

## Team

| Member | Part |
|---|---|
| Essa Ali (team leader) | 02A data analysis, 02B model evaluation, ran the full training run |
| Abdelhady Rady Abdelhady | 01 data engineering |
| Ahmed Al-Sauody Gadelkareem | 03 training |
| Omar Tarek Galal | 04 Gradio app |

## Damage classes (7)

`broken_lamp`, `missing_part`, `dent`, `torn`, `puncture`, `scratch`, `broken_glass`

## Data

- About 13.9k source images with about 36k polygon regions (Vietnamese class names mapped to English, see `data_work/class_mapping.json`).
- Polygons converted to boxes, duplicates handled, 13,680 images and 35,410 boxes after cleaning.
- Duplicate-aware stratified split 70/15/15: 9,576 train, 2,050 val, 2,054 test images.
- Class imbalance 6.8x: `scratch` is 40.6% of boxes, `broken_glass` 6.0%.
- The dataset itself is not in this repo (size). Put `archive.zip` in `raw/` and run notebook 01 to rebuild it.

## Model and results

yolo11s, image size 640, batch 16, 50 epochs, Colab T4 GPU (about 3 hours). The best checkpoint is `models/best.pt`, chosen on validation mAP@50-95 only. The test set was evaluated once.

| | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|
| Validation (2,050 images) | 0.489 | 0.306 | 0.575 | 0.483 |
| Test (2,054 images) | 0.478 | 0.291 | 0.577 | 0.463 |

Per class on validation:

| Class | mAP@50 | mAP@50-95 | Recall |
|---|---|---|---|
| broken_glass | 0.832 | 0.634 | 0.812 |
| missing_part | 0.668 | 0.466 | 0.639 |
| puncture | 0.543 | 0.312 | 0.567 |
| broken_lamp | 0.501 | 0.279 | 0.511 |
| torn | 0.308 | 0.171 | 0.315 |
| dent | 0.287 | 0.132 | 0.258 |
| scratch | 0.284 | 0.150 | 0.276 |

Speed: 6.5 ms per image on a T4 GPU, about 293 ms on 2 CPU cores.

## Limitations

- Weak on `dent` and `scratch` (mAP@50 below 0.30). Overall recall is 0.48, so about half of the labelled damage is missed.
- No photos without damage in the training data, so false alarms on clean areas are possible.
- In app tests it failed on very dark, blurred or heavily compressed photos.
- One baseline run only. No tuning experiments.

Next steps: class balancing or higher resolution, clean images, a larger model, segmentation from the polygons.

## Repo layout

```
config.yaml            all paths and settings (colab and local sections)
src/                   shared code (data prep, split, analysis, training utils, evaluation, logger)
notebooks/             01 data engineering, 02A analysis, 02B evaluation, 03 training, 04 app (run in this order)
app/                   Gradio app (app.py, inference.py, tests, requirements.txt)
tests/                 unit tests
docs/                  logs and how-to-run guides
reports/               charts, CSV results, insights
models/best.pt         trained weights
data_work/             small data-pipeline reports (class mapping, validation report)
```

## Run

Colab (recommended): copy the project folder to `MyDrive/car_damage_project`, put `raw/archive.zip` in place, open each notebook with Google Colab and Run all, in order. See `docs/HOW_TO_RUN_ON_COLAB.md`.

Gradio app only:

```
pip install ultralytics gradio pillow pandas
python app/app.py                      # http://127.0.0.1:7860
CAR_DAMAGE_MODEL=models/best.pt python app/app.py
```

Without a weights file the app falls back to the stock `yolo11n.pt` and shows a "demo model" banner. Deployment notes: `docs/HF_SPACES_DEPLOY.md`.
