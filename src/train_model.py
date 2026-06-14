from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Optional YOLO fine-tune demo")
    parser.add_argument("--base", default="yolov8n.pt")
    parser.add_argument("--data", default="coco8.yaml", help="Ultralytics tiny demo dataset")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    out_dir = root / "reports" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.base)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(out_dir),
        name="yolo_finetune_demo",
        exist_ok=True,
        verbose=True,
    )

    print("Training complete.")
    print(f"Artifacts saved under: {out_dir}")
    print(results)


if __name__ == "__main__":
    main()
