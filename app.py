"""PlateSight IN - Gradio demo for Indian number-plate detection and OCR.

Stage 1: custom YOLOv8n plate detector exported to ONNX, run with onnxruntime (CPU).
Stage 2: RapidOCR (onnxruntime) on each plate crop + Indian plate syntax check.

No PyTorch, no Ultralytics at runtime.
"""

from __future__ import annotations

import os
import sys

import cv2
import gradio as gr
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from src.pipeline import ANPRPipeline  # noqa: E402

MODEL_PATH = os.path.join(HERE, "models", "plate_detector_yolo.onnx")
SAMPLE_PATH = os.path.join(HERE, "examples", "sample_car.jpg")
MAX_SIDE = 1600  # photos larger than this are downscaled before detection

TABLE_HEADERS = ["Plate", "OCR conf", "Indian format", "Detector conf", "Raw OCR", "Layout"]

_pipeline = None


def get_pipeline() -> ANPRPipeline:
    """Build the pipeline once and reuse it across requests."""
    global _pipeline
    if _pipeline is None:
        _pipeline = ANPRPipeline(
            detector_path=MODEL_PATH,
            ocr_backend="rapidocr",
            detector_conf=0.40,
            min_ocr_conf=0.0,
        )
    return _pipeline


def _to_bgr(image) -> np.ndarray:
    """Gradio hands over RGB; OpenCV and the pipeline expect BGR."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / float(longest)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return arr


def read_plates(image, detector_conf: float):
    """Detect plates, read them, and return (annotated RGB image, summary, table rows)."""
    if image is None:
        return None, "Upload a photo of a vehicle first.", []

    pipeline = get_pipeline()
    pipeline.detector.conf = float(detector_conf)

    bgr = _to_bgr(image)
    annotated, detections = pipeline.process_frame(bgr, use_tracking=False)

    rows = []
    for det in detections:
        rows.append(
            [
                det.stabilized_text or "(no read)",
                f"{det.confidence * 100:.0f}%",
                "valid" if det.is_valid_plate else "not checked",
                f"{det.detector_conf * 100:.0f}%",
                det.raw_text or "-",
                "2-line" if det.is_multiline else "1-line",
            ]
        )

    if not detections:
        summary = "No plate found. Try a closer, sharper, better-lit photo with the plate facing the camera."
    else:
        lines = []
        for det in detections:
            tag = "valid Indian plate format" if det.is_valid_plate else "read kept as-is, format not verified"
            lines.append(f"- **{det.stabilized_text or '(no read)'}** - {det.confidence * 100:.0f}% OCR confidence, {tag}")
        summary = f"Found {len(detections)} plate{'s' if len(detections) != 1 else ''}:\n\n" + "\n".join(lines)

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), summary, rows


def load_sample(detector_conf: float):
    """Run the bundled sample on page load so the demo shows a result immediately."""
    sample = cv2.imread(SAMPLE_PATH)
    if sample is None:
        return None, None, "Sample image missing.", []
    sample = cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)
    annotated, summary, rows = read_plates(sample, detector_conf)
    return sample, annotated, summary, rows


def clear_all():
    return None, None, "", []


with gr.Blocks(title="PlateSight IN - Indian Number Plate Reader") as demo:
    gr.Markdown(
        "# PlateSight IN - Indian number plate reader\n"
        "Upload a photo of a car, bike, auto, bus or truck. The detector draws a box around every "
        "number plate it finds and the OCR reads the text. Runs on CPU with ONNX Runtime only."
    )

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(label="Vehicle photo", type="numpy", height=360)
            detector_conf = gr.Slider(
                0.20, 0.90, value=0.40, step=0.05,
                label="Detector confidence threshold",
                info="Lower finds more plates (and more false boxes); higher keeps only confident ones.",
            )
            with gr.Row():
                run_btn = gr.Button("Read plates", variant="primary")
                clear_btn = gr.Button("Clear")
            gr.Examples(examples=[[SAMPLE_PATH]], inputs=[image_in], label="Sample photo")
        with gr.Column():
            image_out = gr.Image(label="Detected plates", type="numpy", height=360)
            summary = gr.Markdown()
            table = gr.Dataframe(
                headers=TABLE_HEADERS,
                datatype=["str"] * len(TABLE_HEADERS),
                label="Plate reads",
                interactive=False,
                wrap=True,
            )

    gr.Markdown(
        "Detection is a YOLOv8n fine-tune exported to ONNX; OCR is RapidOCR with a rule-based "
        "Indian plate format check. Single-image inference is a few hundred milliseconds on a "
        "free CPU core. This is a still-image demo - the repo also has a video pipeline with "
        "tracking, which is not wired into this Space."
    )

    run_btn.click(read_plates, inputs=[image_in, detector_conf], outputs=[image_out, summary, table])
    clear_btn.click(clear_all, inputs=None, outputs=[image_in, image_out, summary, table])
    demo.load(load_sample, inputs=[detector_conf], outputs=[image_in, image_out, summary, table])


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
        theme=gr.themes.Soft(),
    )
