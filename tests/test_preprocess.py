import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import draw_detections, preprocess_frame


def test_preprocess_frame_shape():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = preprocess_frame(img, width=640)
    assert out.shape[0] > 0 and out.shape[1] > 0


def test_draw_detections_runs():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    boxes = [{"label": "part", "conf": 0.9, "xyxy": [10, 10, 50, 50]}]
    out = draw_detections(img, boxes)
    assert out.shape == img.shape


def test_write_and_read_roundtrip(tmp_path):
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    p = tmp_path / "t.jpg"
    cv2.imwrite(str(p), img)
    loaded = cv2.imread(str(p))
    assert loaded is not None
