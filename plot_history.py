"""Plot training curves.

Usage: python plot_history.py [--history outputs/training_history.json]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from config import OUTPUT_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--history", default=str(OUTPUT_DIR / "training_history.json"))
parser.add_argument("--no-show", action="store_true")
args = parser.parse_args()

history_path = Path(args.history)
if not history_path.exists():
    raise FileNotFoundError(f"{history_path} not found. Train a model first.")

with open(history_path, "r") as file:
    history = json.load(file)

tag = history_path.stem.replace("training_history", "").strip("_")
suffix = f"_{tag}" if tag else ""

# (metric key, title) - recall and AUC only exist for newer training runs.
panels = [
    ("accuracy", "Accuracy"),
    ("loss", "Loss"),
    ("recall", "Recall"),
    ("auc", "AUC"),
]

for key, title in panels:
    if key not in history:
        continue
    plt.figure(figsize=(8, 5))
    plt.plot(history[key], label=f"Training {title.lower()}")
    plt.plot(history[f"val_{key}"], label=f"Validation {title.lower()}")
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.title(f"Training and Validation {title}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{key}{suffix}.png", dpi=150)
    if not args.no_show:
        plt.show()
    plt.close()

print(f"Graphs saved in {OUTPUT_DIR}/")
