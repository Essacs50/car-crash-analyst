# Insights for training (for Omar)

> Source of the numbers: **exported dataset (/content/dataset)** — 13,680 images, 35,410 boxes. Every number below is computed from the data; the wording changes with the numbers.

## 1. Class imbalance
- Largest class `scratch` = 14,379 boxes, smallest `broken_glass` = 2,128 → imbalance ratio **6.8x**.
- Under-represented classes (< half of a uniform share of 14.3%): `puncture` (6.8%), `broken_glass` (6.0%).
- Dominant classes (> 2x a uniform share): `scratch` (40.6%).
- Ratio between 3 and 10: moderate imbalance. Run the baseline first, then check per-class recall/AP of the rare classes; if they lag, try one imbalance experiment (e.g. class-aware sampling / image-level oversampling of images containing rare classes) — one change at a time.
- Every class has >= 50 instances in both val and test, so per-class metrics rest on a reasonable number of boxes (min val = 319, min test = 319).

## 2. Object size and `imgsz`
- Absolute size on the ORIGINAL image (COCO-style): small 6.1%, medium 20.6%, large 73.3%.
- After letterbox resize to `imgsz=640` (long side), 15.4% of boxes are < 32² px (median area 11107 px²).
- After letterbox resize to `imgsz=1024` (long side), 7.4% of boxes are < 32² px (median area 28434 px²).
- Only 15.4% small boxes at imgsz=640 (< 20%): `imgsz=640` is probably enough; try 1024 only if the evaluation shows misses concentrated on small boxes (02B reports miss rate per size bucket).
- Relative size (share of image area): tiny 28.6%, small 26.6%, medium 24.2%, large 20.5%.
- 7.4% of boxes cover more than half of the image.
- Size differs by class: highest share of small boxes = `puncture` (18.9%), lowest = `broken_glass` (1.3%). The spread is modest.
- Median box area ranges from 6892 px² (`puncture`) to 317327 px² (`broken_glass`), ratio 46.0x.
- Images come in 68 different sizes; 51.5% have a long side > 1280 px (strong down-scaling at imgsz=640), 2.2% are smaller than 640 px (up-scaled).

## 3. Crowded images
- Boxes per image: mean 2.588, median 2, min 1, max 20, 95th percentile 7.
- 15.6% of images have >= 5 boxes; 0.0% are background (no boxes).
- A noticeable share of crowded images: overlapping boxes → NMS `iou` threshold matters at inference; mosaic augmentation is useful (more objects per sample).
- No background images: the model never sees damage-free images in training, so false positives on clean cars are not penalised by data — worth testing in the app (Saudi's no-damage tests).

## 4. Box shape
- Aspect ratio w/h: median 1.43, 5th–95th percentile 0.39–5.64; 11.8% of boxes are very elongated (> 4:1 or < 1:4).
- Many elongated boxes (typical of scratches): avoid heavy rotation/shear augmentation, which distorts them.

## 5. Split quality
- `val` vs train: class-distribution total-variation distance 0.0003, largest per-class gap 0.02 percentage points.
- `test` vs train: class-distribution total-variation distance 0.0002, largest per-class gap 0.02 percentage points.
- All gaps <= 2 pp: splits are representative of train; val/test metrics can be compared with train distribution without reweighting.
- Share of small boxes per split: train 6.3%, val 6.1%, test 5.5% — consistent.

## 6. Checklist for the training notebook (derived from the points above)
- [ ] Baseline `imgsz=640`; `imgsz=1024` only if evaluation shows small-object misses.
- [ ] Plan an imbalance experiment (ratio 6.8x).
- [ ] Log per-class AP for: `puncture`, `broken_glass`.
- [ ] Select the best model on val only; test is evaluated once at the end (02B).
