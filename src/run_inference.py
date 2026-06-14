from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from evaluate import summarize_detections
from preprocess import draw_detections, load_image, preprocess_frame


def collect_images(input_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [p for p in input_dir.iterdir() if p.suffix.lower() in exts]
    if not files:
        raise FileNotFoundError(
            f"No images found in {input_dir}. Add JPG/PNG files to data/sample_images/"
        )
    return sorted(files)


def run_inference(weights: str, input_dir: Path, output_dir: Path, conf: float) -> None:
    model = YOLO(weights)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    detection_rows: list[dict] = []

    for img_path in collect_images(input_dir):
        img = load_image(img_path)
        proc = preprocess_frame(img)

        results = model.predict(source=proc, conf=conf, verbose=False)
        r0 = results[0]

        boxes: list[dict] = []
        if r0.boxes is not None and len(r0.boxes) > 0:
            names = r0.names
            for b in r0.boxes:
                cls_id = int(b.cls.item())
                conf_v = float(b.conf.item())
                xyxy = [float(x) for x in b.xyxy.squeeze().tolist()]
                label = names.get(cls_id, str(cls_id))
                boxes.append({"label": label, "conf": conf_v, "xyxy": xyxy})
                detection_rows.append(
                    {
                        "image": img_path.name,
                        "label": label,
                        "conf": conf_v,
                        "x1": xyxy[0],
                        "y1": xyxy[1],
                        "x2": xyxy[2],
                        "y2": xyxy[3],
                    }
                )

        annotated = draw_detections(proc, boxes)
        out_path = annotated_dir / f"{img_path.stem}_annotated.jpg"
        import cv2

        cv2.imwrite(str(out_path), annotated)

    pd.DataFrame(detection_rows).to_csv(output_dir / "detections.csv", index=False)
    summarize_detections(
        [{"image": r["image"], "conf": r["conf"]} for r in detection_rows]
    ).to_csv(output_dir / "inference_summary.csv", index=False)

    print(f"Processed {len(collect_images(input_dir))} images")
    print(f"Wrote {output_dir / 'detections.csv'}")
    print(f"Wrote {output_dir / 'inference_summary.csv'}")
    print(f"Annotated images: {annotated_dir}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="YOLO + OpenCV inference PoC")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--input", default=str(root / "data" / "sample_images"))
    parser.add_argument("--output", default=str(root / "reports"))
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    run_inference(
        weights=args.weights,
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        conf=args.conf,
    )


if __name__ == "__main__":
    main()
