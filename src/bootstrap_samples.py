"""Download a few sample images for first-run inference demo."""
from __future__ import annotations

import urllib.request
from pathlib import Path

SAMPLES = [
    (
        "https://ultralytics.com/images/bus.jpg",
        "bus.jpg",
    ),
    (
        "https://ultralytics.com/images/zidane.jpg",
        "zidane.jpg",
    ),
]


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "sample_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    for url, name in SAMPLES:
        target = out_dir / name
        if target.exists():
            print(f"Skip existing {target}")
            continue
        print(f"Downloading {url} -> {target}")
        urllib.request.urlretrieve(url, target)

    print(f"Sample images ready in {out_dir}")


if __name__ == "__main__":
    main()
