FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/tmp/huggingface

WORKDIR /app

# onnxruntime needs libgomp1; libglib2.0-0 covers OpenCV's runtime lookup.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# rapidocr-onnxruntime declares opencv-python (the GUI build) as a dependency.
# Install, then swap in the headless build so the image needs no X libraries.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && (pip uninstall -y opencv-python || true) \
    && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==5.1.0.95

COPY src/ ./src/
COPY models/plate_detector_yolo.onnx ./models/plate_detector_yolo.onnx
COPY examples/ ./examples/
COPY app.py ./

RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860

CMD ["python", "app.py"]
