# Vision AI — YOLO + OpenCV (Production Quality Monitoring PoC)

Computer vision PoC aligned with **production-floor AI** workflows: preprocess images/video frames with **OpenCV**, run **YOLO** detection, validate outputs, and document results for quality/efficiency monitoring use cases.

## Features

- OpenCV preprocessing (resize, denoise, contrast, draw boxes)
- YOLO inference with Ultralytics (`yolov8n.pt` pretrained or your fine-tuned weights)
- Optional fine-tune on small dataset (`coco8` bundled with Ultralytics for quick demo training)
- Evaluation report (detection counts, confidence stats, CSV summary)
- Annotated output images saved to `reports/annotated/`

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 1) Run inference on sample images (downloads yolov8n weights on first run)
python src/run_inference.py

# 2) Optional: quick fine-tune demo (small dataset, few epochs)
python src/train_model.py --epochs 3

# 3) Run tests
pytest
```

## Outputs

- `reports/inference_summary.csv`
- `reports/annotated/*.jpg`
- `reports/training/` (if training script is run)

## Project structure

```
src/
  preprocess.py      # OpenCV utilities
  run_inference.py   # YOLO detect + annotate + CSV report
  train_model.py     # optional YOLO fine-tune
  evaluate.py        # summary metrics helper
tests/
  test_preprocess.py
data/sample_images/  # add your own JPG/PNG images here
reports/
```

## Notes

This is a **PoC** for learning/demo and portfolio use. For manufacturing deployment, add dataset governance, MLOps monitoring, and integration with line systems.
