"""app.py - Gradio UI for AI Car Crash Analyst (Saudi).

Run locally / on Colab / on Hugging Face Spaces:
    python app/app.py                 # local, http://127.0.0.1:7860
    python app/app.py --share         # public gradio.live link (Colab)
    CAR_DAMAGE_MODEL=/path/best.pt python app/app.py

On Spaces the file is run as-is (it must be called app.py and sit at the repo root together with inference.py).
All the logic lives in inference.py; this file only builds the UI.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # so `import inference` works from Colab / notebooks / Spaces
    sys.path.insert(0, str(HERE))

import gradio as gr  # noqa: E402

import inference as inf  # noqa: E402

EXTRA_MODEL_DIRS: list[Path] = []   # notebooks can append e.g. cfg["paths"]["models"] before build_demo()


def _get_spec() -> inf.ModelSpec:
    return inf.resolve_model_path(extra_dirs=EXTRA_MODEL_DIRS)


def _banner(spec: inf.ModelSpec) -> str:
    if spec.is_demo:
        return f"> **WARNING - {inf.DEMO_WARNING}**"
    return f"> Model: `{Path(spec.path).name}` ({spec.source})"


def run_inference(image_path, conf, iou, imgsz):
    """Gradio callback -> (annotated image, status markdown, detections table, counts table)."""
    spec = _get_spec()
    result = inf.analyze_image(image_path, conf=conf, iou=iou, imgsz=int(imgsz), spec=spec,
                               extra_model_dirs=EXTRA_MODEL_DIRS)
    banner = _banner(spec)
    if not result.ok:
        return None, f"{banner}\n\n**{result.message}**", result.detections, result.counts

    lines = [banner, "", f"**{result.message}**", ""]
    timing = f"Inference time: **{result.inference_ms:.0f} ms** on {inf.device_label(result.device)}"
    if result.speed_breakdown:
        sb = result.speed_breakdown
        timing += (f" (preprocess {sb.get('preprocess', 0):.0f} / model {sb.get('inference', 0):.0f} / "
                   f"postprocess+NMS {sb.get('postprocess', 0):.0f} ms)")
    timing += f" - image {result.image_size[0]}x{result.image_size[1]}px, imgsz={int(imgsz)}"
    lines.append(timing)
    for n in result.notes:
        lines.append(f"\n*Note: {n}*")
    return result.annotated, "\n".join(lines), result.detections, result.counts


def on_upload(file_path):
    """Instant feedback right after the upload: show the image, or the validation error."""
    if not file_path:
        return None, ""
    try:
        img, notes = inf.load_image(file_path)
    except inf.AppError as e:
        return None, f"**Error: {e}**"
    return img, "Image loaded. Adjust the threshold if you like, then press **Analyze**." + "".join(
        f"\n\n*Note: {n}*" for n in notes)


def build_demo() -> gr.Blocks:
    d = inf.get_app_defaults()
    spec = _get_spec()
    with gr.Blocks(title="AI Car Crash Analyst") as demo:
        gr.Markdown("# AI Car Crash Analyst\nUpload a car photo - the model finds each damaged region, "
                    "its class and its confidence.")
        banner_md = gr.Markdown(_banner(spec))
        with gr.Row():
            with gr.Column():
                # gr.File (not gr.Image) on purpose: gr.Image rejects wrong/corrupted files with a generic Gradio
                # error before our code runs. With gr.File our own validation produces the friendly messages.
                image_in = gr.File(label="Car photo (jpg / jpeg / png / bmp / webp)", file_count="single",
                                   type="filepath")
                conf = gr.Slider(0.05, 0.95, value=d["conf"], step=0.05, label="Confidence threshold",
                                 info="Higher = fewer, more certain boxes. Lower = catches more, more false alarms.")
                with gr.Accordion("Advanced", open=False):
                    iou = gr.Slider(0.1, 0.95, value=d["iou"], step=0.05, label="NMS IoU threshold",
                                    info="Boxes of the same class overlapping more than this are merged (lower = stricter).")
                    imgsz = gr.Dropdown(list(inf.IMGSZ_CHOICES), value=d["imgsz"] if d["imgsz"] in inf.IMGSZ_CHOICES
                                        else inf.DEFAULT_IMGSZ, label="Inference image size (imgsz)")
                run_btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                image_out = gr.Image(label="Result", interactive=False, format="jpeg")  # jpeg: much faster than png
                status = gr.Markdown()
        gr.Markdown("### Detections")
        det_table = gr.Dataframe(label="Per-detection results", interactive=False)
        gr.Markdown("### Count per class")
        count_table = gr.Dataframe(label="Count per class", interactive=False)

        inputs = [image_in, conf, iou, imgsz]
        outputs = [image_out, status, det_table, count_table]
        run_btn.click(run_inference, inputs=inputs, outputs=outputs, api_name="predict")
        image_in.change(on_upload, inputs=image_in, outputs=[image_out, status], api_name=False)
        # refresh the banner on page load so a freshly dropped best.pt is noticed without restarting
        demo.load(lambda: _banner(_get_spec()), outputs=banner_md)
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI Car Crash Analyst - Gradio app")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link (use on Colab)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--model", default=None, help="path to weights (same as env var CAR_DAMAGE_MODEL)")
    args = ap.parse_args(argv)
    if args.model:
        os.environ[inf.ENV_MODEL_VAR] = args.model
    print(inf.warmup(_get_spec()))
    demo = build_demo()
    demo.queue(max_size=16)
    demo.launch(share=args.share, server_port=args.port, show_error=True)


if __name__ == "__main__":
    main()
