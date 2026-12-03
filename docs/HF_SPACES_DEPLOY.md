# Deploying the app to Hugging Face Spaces (step by step)

> **Status: nothing has been deployed.** This is a guide for when the team (and the supervisor) decide to publish.
> Everything below was written from the app as tested locally (Gradio 6.32, ultralytics 8.4, CPU). The Space build
> itself has **not** been run - expect to adjust a version number if the first build complains.

The app is plain Gradio, so a Space only needs: `app.py`, `inference.py`, `requirements.txt`, a `README.md` with the
Space header, and the trained weights `best.pt`.

---

## 0. Before you start

| Need | Notes |
|---|---|
| Hugging Face account | free: <https://huggingface.co/join> |
| `models/best.pt` | Omar's trained model (copied by `03_Omar_Training.ipynb` to `MyDrive/car_damage_project/models/best.pt`). Without it the Space runs the stock `yolo11n.pt` **demo model** and shows a warning banner. |
| `git` + `git-lfs` | `best.pt` is > 10 MB, Spaces require Git LFS for large files (the Space template already tracks `*.pt` in `.gitattributes`). |
| A write access token | HF profile -> Settings -> Access Tokens -> New token, role **Write**. Used as the password when pushing. Never commit it. |
| Decision | Public or private Space? The demo shows how the model behaves on user photos; uploaded photos are processed in the Space's memory, but a public Space is visible to everybody. Private Space = only you / your org. |

## 1. Create the Space

1. <https://huggingface.co/new-space>
2. **Space name**: e.g. `car-crash-analyst`. **License**: your choice (the dataset/model licence may restrict you - check the dataset terms).
3. **SDK**: **Gradio**. **Hardware**: *CPU basic* (free: 2 vCPU, 16 GB RAM - enough for yolo11s at `imgsz=640`, expect roughly 0.3-1 s per image; measure with the notebook benchmark).
4. Visibility: Public / Private. Click **Create Space**.

## 2. Prepare the files

Spaces expect `app.py` at the **repo root** (our code lives in `app/`, so we flatten it):

```
<space-repo>/
├── app.py              <- copy of app/app.py
├── inference.py        <- copy of app/inference.py
├── requirements.txt    <- copy of app/requirements.txt
├── best.pt             <- models/best.pt   (found automatically: "best.pt next to app.py")
├── app_config.json     <- OPTIONAL: {"conf": 0.25, "iou": 0.45, "imgsz": 640}
└── README.md           <- the Space header below (+ any text you like)
```

`README.md` must start with this YAML header (it tells Spaces how to run the app):

```yaml
---
title: AI Car Crash Analyst
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0        # the version the app was tested with locally; keep in sync with `pip show gradio`
app_file: app.py
pinned: false
---
```

Notes:
- `sdk_version` decides which Gradio the Space installs. That is why `gradio` is **not** in `requirements.txt`.
- The app uses `import inference` (same folder) - this works as-is because `app.py` adds its own folder to `sys.path`.
- `requirements.txt` contains an `--extra-index-url` for **CPU-only torch** (smaller/faster build than the CUDA wheel).
- Do **not** copy `test_app.py`, `test_suite.py` or notebooks; they are not needed at runtime.
- Do not upload the dataset. Do not upload anything from `archive/`.

## 3. Push to the Space

Option A - git (recommended):

```bash
git lfs install
git clone https://huggingface.co/spaces/<your-username>/car-crash-analyst
cd car-crash-analyst

# copy the files listed above into this folder, then:
git lfs track "*.pt"        # normally already tracked by the template's .gitattributes
git add .
git commit -m "Add Gradio app and trained model"
git push                    # username = your HF username, password = the WRITE token
```

Option B - CLI, no git needed:

```bash
pip install -U huggingface_hub
hf auth login                                   # paste the write token
hf upload <your-username>/car-crash-analyst . . --repo-type=space
```

(The CLI command name changed across `huggingface_hub` versions - older ones use `huggingface-cli`. Check `hf --help`.)

## 4. Watch the build

Space page -> **Logs** tab. First build downloads torch + ultralytics (a few minutes). When it says *Running*, open the
**App** tab and test with 3 images (a damaged car, a clean car, a non-car photo).

Optional Space **Variables** (Settings -> Variables and secrets):

| Name | Value | Why |
|---|---|---|
| `YOLO_CONFIG_DIR` | `/tmp/Ultralytics` | ultralytics writes a settings file; the home directory may be read-only |
| `CAR_DAMAGE_MODEL` | `best.pt` or a full path | only if the weights are not in the repo root |

## 5. Checks after the first successful build

- [ ] Banner shows `Model: best.pt` and **not** the yellow "DEMO MODEL" warning.
- [ ] Class names in results are the 7 damage classes (`broken_lamp, missing_part, dent, torn, puncture, scratch, broken_glass`), not COCO names.
- [ ] Uploading a `.txt` file or a corrupted jpg gives the friendly error message, not a stack trace.
- [ ] Inference time shown in the UI is reasonable on CPU basic. Record it in `docs/04_Saudi_LOG.md`.

## 6. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Build fails on `torch` / `--extra-index-url` | remove the `--extra-index-url` line and the explicit `torch`/`torchvision` lines; `ultralytics` will pull torch itself (bigger build, still works) |
| `ModuleNotFoundError: gradio` or Gradio API errors | `sdk_version` in README header does not match what the app was written for - set it to the version used locally |
| `ImportError: libGL.so.1` | you installed `opencv-python` instead of `opencv-python-headless` |
| Space shows the demo-model warning | `best.pt` is missing / not LFS-tracked / wrong folder; check the file list on the *Files* tab (size should be MBs, not a 130-byte pointer) |
| Out of memory | lower `imgsz` in `app_config.json` or upgrade hardware |
| First request very slow | the app warms the model at start-up; on a free Space that sleeps, the first visit after sleeping waits for the restart |
| Free Space went to sleep | normal after a period of inactivity; it wakes on the next visit |

## 7. Updating the model later

Replace `best.pt` in the Space repo (commit + push). The Space restarts automatically. Keep a note in
`docs/04_Saudi_LOG.md` of which run/experiment the deployed `best.pt` came from.

## 8. Alternative: keep the weights out of the Space repo

Upload `best.pt` to a (private) *model* repo and have the app download it with `huggingface_hub.hf_hub_download(...)`
using a Space **secret** token. This is **not implemented** in the current code; it is only worth doing if the model is
too big for the Space repo or must stay private.
