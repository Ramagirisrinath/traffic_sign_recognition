"""Prediction report helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


def generate_report(
    filename: str,
    top3_predictions: list[dict[str, float | str]],
    gradcam_available: bool,
) -> dict[str, Any]:
    """Create a JSON-serializable prediction report."""
    top1 = top3_predictions[0] if top3_predictions else {"class": "Unknown", "confidence": 0.0}
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "top1_class": top1["class"],
        "top1_confidence": float(top1["confidence"]),
        "top3": top3_predictions,
        "gradcam_available": gradcam_available,
        "model_type": "SE-CNN with Grad-CAM",
        "dataset": "GTSRB (8 classes)",
    }


def dict_to_json_bytes(report_dict: dict[str, Any]) -> bytes:
    """Convert a report dictionary to UTF-8 encoded JSON bytes."""
    return json.dumps(report_dict, indent=2).encode("utf-8")
