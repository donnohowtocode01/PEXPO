"""Shared settings for PEXPO. Change values here, not in every script."""

import os
from pathlib import Path

PROJECT_GITHUB_URL = os.environ.get("PEXPO_GITHUB_URL", "").strip()
PROJECT_DOWNLOAD_URL = os.environ.get("PEXPO_DOWNLOAD_URL", "").strip()

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
# Used until evaluate.py selects and saves a threshold from validation data.
THRESHOLD = 0.5

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
MRI_VALIDATION_DATA_DIR = DATA_DIR / "mri_validation"

CNN_MODEL_PATH = MODEL_DIR / "pexpo_cnn.keras"
TRANSFER_MODEL_PATH = MODEL_DIR / "pexpo_mobilenet.keras"
CLASS_PATH = MODEL_DIR / "class_indices.json"
MRI_VALIDATOR_MODEL_PATH = MODEL_DIR / "pexpo_mri_validator.keras"
MRI_VALIDATOR_METADATA_PATH = MODEL_DIR / "pexpo_mri_validator.json"


def ensure_dirs():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def set_seed(seed=SEED):
    """Seed Python, NumPy and TensorFlow so runs are repeatable."""
    import random

    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
