from __future__ import annotations

import pandas as pd


def summarize_detections(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["image", "num_detections", "avg_confidence", "max_confidence"])

    df = pd.DataFrame(rows)
    summary = (
        df.groupby("image", as_index=False)
        .agg(
            num_detections=("conf", "count"),
            avg_confidence=("conf", "mean"),
            max_confidence=("conf", "max"),
        )
        .sort_values("image")
    )
    summary["avg_confidence"] = summary["avg_confidence"].round(4)
    summary["max_confidence"] = summary["max_confidence"].round(4)
    return summary
