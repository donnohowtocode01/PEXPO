"""Stratified k-fold cross-validation for the baseline CNN.

Usage:
    python cross_validate.py
    python cross_validate.py --folds 5 --epochs 15

Uses train + validation images.
The independent test folder is never used.
"""

import argparse
import hashlib

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    OUTPUT_DIR,
    SEED,
    TRAIN_DIR,
    VAL_DIR,
    ensure_dirs,
    set_seed,
)

from data import check_folders
from model import build_cnn
from utils import select_threshold

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def parse_args():

    parser = argparse.ArgumentParser(description="Run stratified cross-validation.")

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    return parser.parse_args()


def collect_dataset():

    rows = []

    for folder in (TRAIN_DIR, VAL_DIR):

        for path in folder.rglob("*"):

            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:

                rows.append(
                    {
                        "filepath": str(path),
                        "label": path.parent.name,
                    }
                )

    data = pd.DataFrame(rows)
    if data.empty:
        return data

    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    data["hash"] = data["filepath"].map(sha256)

    # Preserve one representative of an exact duplicate. Remove any hash
    # associated with more than one class so it cannot leak by label.
    hash_labels = data.groupby("hash")["label"].nunique()
    conflict_hashes = set(hash_labels[hash_labels > 1].index)
    data = data[~data["hash"].isin(conflict_hashes)]
    data = data.drop_duplicates(subset=["hash"], keep="first")
    return data.drop(columns=["hash"])


def validate_dataset(data, folds):

    classes = sorted(data["label"].unique())

    if len(classes) != 2:

        raise ValueError(f"Expected exactly two classes. Found: {classes}")

    counts = data["label"].value_counts()

    for class_name in classes:

        if counts[class_name] < folds:

            raise ValueError(
                f"Class '{class_name}' has only "
                f"{counts[class_name]} images. "
                f"At least {folds} are needed for "
                "stratified cross-validation."
            )

    if len(data) < folds:

        raise ValueError("Number of images must be at least the number of folds.")

    return classes


def safe_binary_metrics(actual, predictions, probabilities):
    metrics = {
        "accuracy": accuracy_score(actual, predictions),
        "precision": precision_score(
            actual,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            actual,
            predictions,
            zero_division=0,
        ),
    }

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    ).ravel()
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    try:
        metrics["auc"] = roc_auc_score(actual, probabilities)
    except (TypeError, ValueError):
        metrics["auc"] = float("nan")

    return metrics


def main():

    args = parse_args()

    if args.folds < 2:

        raise ValueError("At least 2 folds are required.")

    if args.epochs < 1:

        raise ValueError("Epochs must be at least 1.")

    ensure_dirs()
    check_folders()

    data = collect_dataset()

    if data.empty:

        raise ValueError("No images found in train and validation folders.")

    class_names = validate_dataset(
        data,
        args.folds,
    )

    print(f"\nTotal images: {len(data)}")

    print(f"Classes: {class_names}")

    print("\nClass distribution:")

    print(data["label"].value_counts())

    # ---------------- DATA GENERATORS ----------------

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        zoom_range=0.1,
        brightness_range=(0.9, 1.1),
        horizontal_flip=True,
    )

    plain_datagen = ImageDataGenerator(rescale=1.0 / 255)

    flow_args = {
        "x_col": "filepath",
        "y_col": "label",
        "target_size": IMAGE_SIZE,
        "class_mode": "binary",
        "classes": class_names,
        "interpolation": "nearest",
    }

    # ---------------- STRATIFIED FOLDS ----------------

    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=SEED,
    )

    results = []

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(
            data["filepath"],
            data["label"],
        ),
        start=1,
    ):

        print(f"\n========== FOLD {fold}/{args.folds} ==========")

        tf.keras.backend.clear_session()
        set_seed()

        train_df = data.iloc[train_indices].copy()

        test_df = data.iloc[test_indices].copy()

        inner_train_df, validation_df = train_test_split(
            train_df,
            test_size=0.20,
            stratify=train_df["label"],
            random_state=SEED + fold,
        )

        train_generator = train_datagen.flow_from_dataframe(
            inner_train_df,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=SEED + fold,
            **flow_args,
        )

        validation_generator = plain_datagen.flow_from_dataframe(
            validation_df,
            batch_size=16,
            shuffle=False,
            **flow_args,
        )

        test_generator = plain_datagen.flow_from_dataframe(
            test_df,
            batch_size=16,
            shuffle=False,
            **flow_args,
        )

        # Compute class weights using this fold's training data.
        labels = train_generator.classes

        classes = np.unique(labels)

        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=labels,
        )

        class_weights = {
            int(class_id): float(weight) for class_id, weight in zip(classes, weights)
        }

        # Build a fresh model for every fold.
        model = build_cnn()

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
                verbose=0,
            ),
        ]

        model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=args.epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=0,
        )

        # ---------------- FOLD EVALUATION ----------------

        validation_probabilities = model.predict(
            validation_generator,
            verbose=0,
        ).ravel()
        validation_actual = validation_generator.classes

        threshold = select_threshold(
            validation_actual,
            validation_probabilities,
        )

        probabilities = model.predict(
            test_generator,
            verbose=0,
        ).ravel()

        actual = test_generator.classes

        predictions = (probabilities >= threshold).astype(int)

        fold_metrics = safe_binary_metrics(
            actual,
            predictions,
            probabilities,
        )
        fold_result = {"fold": fold, "threshold": threshold, **fold_metrics}

        results.append(fold_result)

        print(f"Selected threshold: {threshold:.4f}")
        for metric in ("accuracy", "precision", "recall", "specificity", "auc"):
            value = fold_metrics[metric]
            label = "AUC" if metric == "auc" else metric.capitalize()
            print(f"{label}: {value:.4f}" if np.isfinite(value) else f"{label}: N/A")

    # ---------------- SAVE RESULTS ----------------

    table = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "cross_validation.csv"

    table.to_csv(
        output_path,
        index=False,
    )

    print(f"\n========== {args.folds}-FOLD SUMMARY ==========")

    for metric in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "auc",
    ):
        valid = table[metric].dropna()
        metric_label = {
            "auc": "AUC",
            "precision": "Precision",
            "recall": "Recall",
            "specificity": "Specificity",
            "accuracy": "Accuracy",
        }[metric]
        if valid.empty:
            print(f"{metric_label:12s}: N/A")
            continue
        mean = valid.mean()
        std = valid.std(ddof=1) if len(valid) > 1 else 0.0
        print(f"{metric_label:12s}: {mean:.4f} +/- {std:.4f}")

    print(f"\nPer-fold results saved to: {output_path}")

    print(
        "\nReminder: these are image-level folds. "
        "If multiple images belong to the same patient, "
        "patient-level grouping is needed to avoid leakage."
    )


if __name__ == "__main__":
    main()
