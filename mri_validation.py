"""Separate brain-MRI input validation, independent of tumour classification."""

import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMAGE_SIZE
from preprocess import prepare_image

VALIDATOR_CLASS_ORDER = ("non_mri", "brain_mri")
VALIDATION_CATEGORIES = (
    "dashboards",
    "charts",
    "documents",
    "screenshots",
    "photographs",
    "other_medical",
)
VALIDATOR_ARTIFACT_VERSION = 1
MAX_FALSE_ACCEPT_RATE = 0.01
MAX_FALSE_REJECT_RATE = 0.10


def build_mri_validator():
    """Build a separate binary classifier whose positive class is brain MRI."""
    inputs = layers.Input(shape=IMAGE_SIZE + (3,), name="mri_image")
    x = layers.RandomRotation(0.03, fill_mode="nearest", name="train_rotation")(inputs)
    x = layers.RandomZoom(0.08, fill_mode="nearest", name="train_zoom")(x)
    for index, filters in enumerate((32, 64, 128, 192), start=1):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"validator_conv_{index}",
        )(x)
        x = layers.BatchNormalization(name=f"validator_norm_{index}")(x)
        x = layers.Activation("relu", name=f"validator_relu_{index}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"validator_pool_{index}")(x)
    x = layers.GlobalAveragePooling2D(name="validator_pooling")(x)
    x = layers.Dropout(0.35, name="validator_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="brain_mri_score")(x)
    model = models.Model(inputs, outputs, name="pexpo_mri_validator")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def _model_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mri_validator(model_path, metadata_path):
    """Load only a threshold-calibrated validator that passed held-out checks."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "The separate brain-MRI validation model and its metadata are required."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("MRI validator metadata is missing or invalid.") from error

    if (
        metadata.get("artifact_version") != VALIDATOR_ARTIFACT_VERSION
        or metadata.get("class_order") != list(VALIDATOR_CLASS_ORDER)
        or metadata.get("positive_class") != "brain_mri"
        or metadata.get("ready_for_use") is not True
    ):
        raise ValueError(
            "MRI validator metadata is incomplete or the held-out results failed."
        )

    if metadata.get("model_sha256") != _model_sha256(model_path):
        raise ValueError("MRI validator metadata does not match the model file.")

    thresholds = metadata.get("thresholds", {})
    accept_threshold = thresholds.get("accept")
    reject_threshold = thresholds.get("reject")
    if (
        not isinstance(accept_threshold, (int, float))
        or not isinstance(reject_threshold, (int, float))
        or not np.isfinite(accept_threshold)
        or not np.isfinite(reject_threshold)
        or not 0 <= reject_threshold < accept_threshold <= 1
    ):
        raise ValueError("MRI validator thresholds are invalid.")

    for split in ("validation", "test"):
        metrics = metadata.get(split)
        if not isinstance(metrics, dict) or not {
            "false_accept_rate",
            "false_reject_rate",
            "non_mri_count",
            "brain_mri_count",
        }.issubset(metrics):
            raise ValueError(f"MRI validator {split} metrics are missing.")
        if (
            metrics["false_accept_rate"] > MAX_FALSE_ACCEPT_RATE
            or metrics["false_reject_rate"] > MAX_FALSE_REJECT_RATE
        ):
            raise ValueError(f"MRI validator {split} metrics exceed safe limits.")

    model = tf.keras.models.load_model(model_path)
    if (
        model.input_shape != (None, *IMAGE_SIZE, 3)
        or model.output_shape != (None, 1)
    ):
        raise ValueError("MRI validator has an incompatible input or output shape.")
    return model, metadata


def score_brain_mri(model, image):
    """Return the separate validator's probability for the brain-MRI class."""
    score = float(model.predict(prepare_image(image), verbose=0)[0][0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("MRI validator returned an invalid score.")
    return score


def decide_mri_status(score, metadata):
    """Reject unverified inputs; only scores above the calibrated cutoff pass."""
    thresholds = metadata["thresholds"]
    if score >= thresholds["accept"]:
        status = "verified"
    elif score <= thresholds["reject"]:
        status = "invalid"
    else:
        status = "uncertain"
    return {
        "status": status,
        "score": float(score),
        "accept_threshold": float(thresholds["accept"]),
        "reject_threshold": float(thresholds["reject"]),
    }
