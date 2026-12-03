"""Generator for notebooks/04_Saudi_App.ipynb  (run: python -X utf8 notebooks/_build_04_saudi_app.py).
The notebook is thin: logic lives in app/inference.py, app/app.py and app/test_suite.py."""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "04_Saudi_App.ipynb"
nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    cells.append(nbf.v4.new_code_cell(t.strip("\n")))


md("""
# 04 - Saudi: Application + Deployment (AI Car Crash Analyst)

Gradio app (`app/app.py`) + inference logic (`app/inference.py`) + final tests (`app/test_suite.py`).

**Colab:** runtime = **T4 GPU** (GPU benchmark needs it; the app itself also runs on CPU).
Run the cells in order. The public demo link (`share=True`) is printed by the *Launch* cell.
**Local:** runs with the stock `yolo11n.pt` (demo model) - nothing is shared, the server is closed at the end.

Model used = `models/best.pt` if it exists (Omar's trained model), otherwise the stock `yolo11n.pt` with a visible warning.
""")

md("## 1. Setup (cell-1 pattern: Drive, pip, sys.path, config, seed, versions)")
code('''
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/car_damage_project")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "gradio>=5.0",
                    "pandas", "tabulate"], check=True)
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from common import load_config, set_seed, print_env
import logger

cfg = load_config()                 # mode auto-detected: colab / local
set_seed(cfg.get("seed", 42))
print("ROOT:", ROOT, "| mode:", cfg["mode"])
print_env()                         # versions + nvidia-smi
logger.configure(cfg, sample_n=0)   # sample_n is set to the real number of test images later
''')

md("## 2. Load the model (best.pt if present, otherwise the stock demo model + warning)")
code('''
import pandas as pd
import inference as inf
import test_suite as ts

spec = inf.resolve_model_path(extra_dirs=[cfg["paths"]["models"]])
model = inf.load_model(spec)
names = inf.model_class_names(model)
print("weights  :", spec.path)
print("source   :", spec.source)
print("is_demo  :", spec.is_demo)
print("classes  :", len(names), list(names.values())[:10], "..." if len(names) > 10 else "")
for w in spec.warnings:
    print("WARNING:", w)
if spec.is_demo:
    print("\\n" + inf.DEMO_WARNING)

logger.log_result("Saudi", "App - model loaded", {
    "weights": spec.path, "found via": spec.source, "demo model (not trained on car damage)": spec.is_demo,
    "n classes": len(names), "classes": ", ".join(names.values()) if len(names) <= 10 else f"{len(names)} (COCO)"})
''')

md("## 3. Single-image sanity check")
code('''
real = ts.collect_real_images(cfg, n_unseen=4, n_multi=3)
print({k: len(v) for k, v in real.items()}, "| source:", real["unseen"][0][1] if real["unseen"] else "no images found")
assert real["unseen"], "no test images found - check cfg paths (dataset_dir / archive_dir)"
res = inf.analyze_image(real["unseen"][0][0], model=model, spec=spec)
print(res.message, "|", res.inference_ms, "ms |", res.image_size, "|", res.notes)
display(res.annotated.resize((res.annotated.width // 2, res.annotated.height // 2)))
display(res.detections)
display(res.counts)
''')

md("""
## 4. Launch the Gradio app
`share=True` on Colab gives a public `*.gradio.live` link (valid ~1 week while this notebook session is alive).
Set `LAUNCH_SHARE = False` to disable. The server runs in the background, so the next cells keep working.
""")
code('''
import importlib.util

spec_app = importlib.util.spec_from_file_location("car_damage_app", ROOT / "app" / "app.py")
app_module = importlib.util.module_from_spec(spec_app)
spec_app.loader.exec_module(app_module)
app_module.EXTRA_MODEL_DIRS.append(Path(cfg["paths"]["models"]))   # so best.pt in models/ is found

LAUNCH_SHARE = IN_COLAB           # public link on Colab only
KEEP_DEMO_ALIVE = IN_COLAB        # locally the server is closed at the end of the notebook

print(inf.warmup(spec))           # first prediction is slow (setup) - do it before users arrive
demo = app_module.build_demo()
demo.queue(max_size=16)
_, local_url, share_url = demo.launch(share=LAUNCH_SHARE, prevent_thread_lock=True, show_error=True)
print("local url :", local_url)
print("share url :", share_url)
''')

md("### 4b. Prove the server answers (call it like a real client)")
code('''
from gradio_client import Client, handle_file

client = Client(local_url, verbose=False)
img_path = str(real["unseen"][0][0])
out = client.predict(handle_file(img_path), 0.25, 0.45, 640, api_name="/predict")
print(out[1])                                   # status markdown (banner + result + timing)
print("detections table rows:", len(out[2]["data"]), "| counts table rows:", len(out[3]["data"]))

bad = Path(cfg["paths"]["reports"]) / "_not_an_image.txt"
bad.parent.mkdir(parents=True, exist_ok=True)
bad.write_text("this is not an image")
out_bad = client.predict(handle_file(str(bad)), 0.25, 0.45, 640, api_name="/predict")
print("\\nwrong file type through the live server ->", out_bad[1].splitlines()[-1])
bad.unlink()

logger.log_result("Saudi", "App - live server check", {
    "local_url": local_url, "share_url": share_url or "none (share disabled / local)",
    "valid image -> status": out[1].splitlines()[2] if len(out[1].splitlines()) > 2 else out[1],
    "wrong file type -> message": out_bad[1].splitlines()[-1]})
''')

md("## 5. Benchmark: inference time per image (GPU and CPU)")
code('''
import torch

bench_imgs = [p for p, _, _ in (real["unseen"] + real["multi_damage"])][:5]
rows = []
for dev in ["cpu"] + (["0"] if torch.cuda.is_available() else []):
    b = inf.benchmark_model(model, bench_imgs, device=dev, imgsz=640, warmup=2, repeats=3)
    b["hardware"] = inf.device_label(dev) if dev != "cpu" else f"CPU ({os.cpu_count()} logical cores)"
    rows.append(b)
if not torch.cuda.is_available():
    print("No GPU in this runtime -> GPU row missing. On Colab choose Runtime > Change runtime type > T4 GPU.")
bench = pd.DataFrame(rows)
out_csv = Path(cfg["paths"]["reports"]) / "csv"
out_csv.mkdir(parents=True, exist_ok=True)
bench.to_csv(out_csv / "app_benchmark.csv", index=False)
display(bench)

note = "" if torch.cuda.is_available() else "\\n\\nGPU row: not measured in this runtime."
logger.log_result("Saudi", "App - inference time (model.predict, imgsz=640, first 2 calls discarded)",
                  bench.to_markdown(index=False) + note if hasattr(bench, "to_markdown") else bench)
''')

md("""
## 6. Final test suite
Categories: unseen images, multi-damage images, no-damage images, low-quality/dark images, plus error paths.
Annotated outputs -> `reports/charts/app_tests/<category>/`, table -> `reports/csv/app_tests.csv`.

*Unseen* = the frozen **test** split when `dataset/` exists (Colab); locally the original validation folder is used
(read-only) and is **not** guaranteed unseen. *No-damage* images are synthesized (no clean car photos in the dataset);
drop real clean-car photos into `app/test_images/no_damage/` and they are included automatically.
""")
code('''
charts_dir = Path(cfg["paths"]["reports"]) / "charts" / "app_tests"
suite = ts.run_suite(cfg, model, spec, charts_dir, user_no_damage_dir=ROOT / "app" / "test_images" / "no_damage")
errs = ts.error_path_checks(model, spec)

# one CSV: detection rows + error-path rows (error rows reuse the columns: image=case, outcome=PASS/FAIL)
err_rows = pd.DataFrame({"category": "error_paths", "image": errs["case"], "variant": "-", "source": "synthesized bad input",
                         "ok": errs["got_ok"], "message": errs["message_shown_to_user"],
                         "outcome": errs["passed"].map({True: "PASS", False: "FAIL"})})
all_rows = pd.concat([suite, err_rows], ignore_index=True)
all_rows.to_csv(out_csv / "app_tests.csv", index=False)
sheet = ts.make_contact_sheet(charts_dir)
print("saved:", out_csv / "app_tests.csv", "|", sheet)
display(suite.drop(columns=["message"]))
display(errs)
''')

code('''
summary = (suite.groupby("category")
           .agg(images=("image", "count"), with_detections=("n_det", lambda s: int((s > 0).sum())),
                mean_boxes=("n_det", "mean"), mean_ms=("inference_ms", "mean")).round(1).reset_index())
display(summary)
if sheet is not None:
    display(__import__("PIL.Image", fromlist=["Image"]).open(sheet))

n_images = len(suite)
logger.configure(cfg, sample_n=n_images)       # label the next entries with the real number of images used
logger.log_result("Saudi", f"App - final test suite per category ({n_images} images)", summary)
logger.log_result("Saudi", "App - final test suite per image (csv: reports/csv/app_tests.csv)",
                  suite[["category", "image", "variant", "gt_boxes", "n_det", "pred_classes", "max_conf",
                         "n_det_on_original", "inference_ms", "outcome"]])
logger.log_result("Saudi", "App - error-path checks", errs[["case", "got_ok", "message_shown_to_user", "passed"]])
print("error paths passed:", int(errs["passed"].sum()), "/", len(errs))
''')

md("## 7. Wrap-up")
code('''
if KEEP_DEMO_ALIVE:
    print("Demo is still running. Public link:", share_url or local_url)
    print("Stop it with demo.close() or by disconnecting the runtime.")
else:
    demo.close()
    print("Local run: Gradio server closed.")
''')

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, OUT)
print("wrote", OUT)
