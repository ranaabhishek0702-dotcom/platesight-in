> **Archived. Superseded by [platesight-tracker](https://github.com/ranaabhishek0702-dotcom/platesight-tracker).**
> Kept for history: this is the single-image demo that reads one uploaded photo. Development continues in platesight-tracker, which adds video, tracking and an event log.

# PlateSight IN - Indian number plate reader

Upload a photo of a car, bike, auto, bus or truck. The app draws a box around every number
plate it finds and prints the text it reads.

## How it works

Two stages, both on ONNX Runtime, CPU only:

1. **Detection** - a YOLOv8n model fine-tuned on Indian plates, exported to ONNX
   (`models/plate_detector_yolo.onnx`, 12.2 MiB, FP32). No PyTorch or Ultralytics at runtime.
2. **OCR** - RapidOCR (PP-OCR detection + recognition models on onnxruntime) reads each plate
   crop. A rule-based validator then checks the Indian format (state code, RTO digits, series,
   number) and corrects common character confusions such as `O`/`0` and `I`/`1`. It handles
   both 1-line and 2-line plates.

The app shows the raw OCR text next to the validated text, so you can see what was actually read
before correction.

## Honest notes

- **Licence of the weights.** The detector is a YOLOv8 fine-tune, so it inherits Ultralytics'
  AGPL-3.0 terms. That is why this demo is AGPL-3.0 even though the upstream project's code is
  MIT. If you reuse the weights in a product, the AGPL obligations come with them.
- **OCR is third party.** RapidOCR, Apache-2.0, with pretrained PP-OCR models. This project did
  not train the recogniser.
- **What you can check here.** The demo runs the real ONNX detector and the real OCR, end to end,
  on any image you upload. Nothing is mocked or pre-computed.
- **Repo-reported, not re-measured here.** Detection mAP@0.50 0.990 and OCR exact match 71.7%
  come from the upstream project's own held-out splits (169 test images, 254 labelled crops).
  They depend on those splits, and this demo does not re-run the evaluation harness.
- **Free hosting.** The demo runs on a free Render web service, which sleeps after 15 minutes
  without traffic. The first visit after a quiet spell can take 30-60 seconds while it wakes and
  loads the models; after that a single image takes a few hundred milliseconds.
- **Still images only.** The upstream repo also has a video pipeline with per-track OCR caching.
  It is not wired into this demo.
- **Accuracy.** Small, blurry, steeply angled or badly lit plates will miss or misread. Lowering
  the detector threshold finds more plates and more false boxes.

## Files

- `app.py` - Gradio UI
- `src/` - detector wrapper, RapidOCR reader, Indian plate validator, pipeline
- `models/plate_detector_yolo.onnx` - detector weights
- `examples/sample_car.jpg` - the sample photo loaded on first open

## Deploy

The repo carries a `Dockerfile` and a `render.yaml`, so a free Render web service deploys it
with no configuration. The same image works on Hugging Face Spaces or any Docker host.

## Run locally

```bash
docker build -t platesight .
docker run --rm -p 7860:7860 platesight
```

Then open http://localhost:7860.

## Upstream

Code and training pipeline: https://github.com/ranaabhishek0702-dotcom/LicensePlateReader-LPR-
