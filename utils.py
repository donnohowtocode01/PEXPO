"""Small helpers."""

import json

import numpy as np
from sklearn.metrics import roc_curve

from config import MODEL_DIR, OUTPUT_DIR, THRESHOLD


def save_history(history_dict, filename):
    OUTPUT_DIR.mkdir(exist_ok=True)
    clean = {key: [float(v) for v in values] for key, values in history_dict.items()}
    with open(OUTPUT_DIR / filename, "w") as file:
        json.dump(clean, file, indent=4)


def select_threshold(actual, probabilities, default=THRESHOLD):
    """Choose a validation threshold with Youden's J, falling back if needed."""
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        actual,
        probabilities,
    )
    youden_j = true_positive_rate - false_positive_rate
    best = int(np.argmax(youden_j))
    if youden_j[best] <= 0:
        print("WARNING: scores do not separate the classes; " f"using {default:.4f}.")
        return default
    return float(np.clip(thresholds[best], 0.0, 1.0))


def save_threshold(tag, value):
    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / f"threshold_{tag}.json", "w") as file:
        json.dump({"threshold": float(value)}, file, indent=2)


def load_threshold(model_path, default=THRESHOLD):
    """Load a model's saved validation threshold, or use the documented default."""
    path = MODEL_DIR / f"threshold_{model_path.stem}.json"
    if not path.exists():
        return default
    with open(path, "r") as file:
        payload = json.load(file)
    if not isinstance(payload, dict) or "threshold" not in payload:
        raise ValueError(f"Invalid threshold data in {path}.")
    value = payload["threshold"]
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"Invalid threshold in {path}.")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Threshold in {path} must be between 0 and 1.")
    return float(value)
