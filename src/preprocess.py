from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def preprocess_frame(img: np.ndarray, width: int = 640) -> np.ndarray:
    """Resize keeping aspect ratio, mild denoise + CLAHE contrast for robustness."""
    h, w = img.shape[:2]
    if w > width:
        scale = width / float(w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def draw_detections(img: np.ndarray, boxes: list[dict]) -> np.ndarray:
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b["xyxy"])
        label = f"{b['label']} {b['conf']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 180, 255), 2)
        cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
    return out
