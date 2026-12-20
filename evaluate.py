"""Evaluate a trained model on the test folder.

Usage:
    python evaluate.py
    python evaluate.py --model models/pexpo_mobilenet.keras
    python evaluate.py --no-show
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    CNN_MODEL_PATH,
    IMAGE_SIZE,
    OUTPUT_DIR,
    SEED,
    TEST_DIR,
    VAL_DIR,
    ensure_dirs,
)
from data import load_class_names
from utils import save_threshold, select_threshold


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PEXPO model on the test dataset."
    )

    parser.add_argument(
        "--model",
        default=str(CNN_MODEL_PATH),
        help="Path to the trained .keras model.",
    )

    parser.add_argument(
        "--data",
        default=str(TEST_DIR),
        help="Path to the test dataset directory.",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening display windows.",
    )

    return parser.parse_args()


def sensitivity_specificity(actual, predictions):
    """Calculate sensitivity and specificity for the positive class."""

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return sensitivity, specificity


def bootstrap_ci(actual, probabilities, threshold, rounds=1000):
    """Calculate bootstrap 95% confidence intervals for accuracy and AUC."""

    rng = np.random.default_rng(SEED)

    accuracies = []
    aucs = []

    for _ in range(rounds):

        indices = rng.integers(
            0,
            len(actual),
            len(actual),
        )

        sample_actual = actual[indices]
        sample_probabilities = probabilities[indices]

        sample_predictions = (sample_probabilities >= threshold).astype(int)

        accuracies.append(
            accuracy_score(
                sample_actual,
                sample_predictions,
            )
        )

        # AUC requires both classes to be present.
        if len(np.unique(sample_actual)) == 2:
            aucs.append(
                roc_auc_score(
                    sample_actual,
                    sample_probabilities,
                )
            )

    accuracy_ci = np.percentile(
        accuracies,
        [2.5, 97.5],
    )

    if aucs:
        auc_ci = np.percentile(
            aucs,
            [2.5, 97.5],
        )
    else:
        auc_ci = (np.nan, np.nan)

    return accuracy_ci, auc_ci


def main():

    args = parse_args()

    ensure_dirs()

    model_path = Path(args.model)
    data_path = Path(args.data)
    validation_path = VAL_DIR

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {data_path}")
    if not validation_path.exists():
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    tag = model_path.stem

    # Load the exact class ordering saved during training.
    names = load_class_names()

    if len(names) != 2:
        raise ValueError("PEXPO expects exactly two classes.")

    expected_mapping = {name: index for index, name in enumerate(names)}

    # Do not allow the test generator to independently
    # choose a different class ordering.
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_set = test_datagen.flow_from_directory(
        str(data_path),
        target_size=IMAGE_SIZE,
        batch_size=16,
        class_mode="binary",
        classes=names,
        interpolation="nearest",
        shuffle=False,
    )

    if test_set.class_indices != expected_mapping:
        raise ValueError("Test class mapping does not match training class mapping.")

    counts = np.bincount(
        test_set.classes,
        minlength=2,
    )

    if np.any(counts == 0):
        raise ValueError("Both classes must be present in the test dataset.")

    print(f"\nModel: {model_path}")
    print(f"Test images: {len(test_set.classes)}")
    print(f"{names[0]}: {counts[0]}")
    print(f"{names[1]}: {counts[1]}")

    if len(test_set.classes) < 100:
        print(
            "\nWARNING: Fewer than 100 test images. "
            "Results may have considerable uncertainty."
        )

    validation_datagen = ImageDataGenerator(rescale=1.0 / 255)
    validation_set = validation_datagen.flow_from_directory(
        str(validation_path),
        target_size=IMAGE_SIZE,
        batch_size=16,
        class_mode="binary",
        classes=names,
        interpolation="nearest",
        shuffle=False,
    )

    if validation_set.class_indices != expected_mapping:
        raise ValueError(
            "Validation class mapping does not match training class mapping."
        )
    if np.any(np.bincount(validation_set.classes, minlength=2) == 0):
        raise ValueError("Both classes must be present in the validation dataset.")

    # Load the trained model once. Validation is used only to choose the
    # threshold; test-set labels and probabilities are not used in selection.
    model = tf.keras.models.load_model(model_path)

    validation_actual = validation_set.classes
    validation_probabilities = model.predict(
        validation_set,
        verbose=0,
    ).ravel()

    threshold = select_threshold(validation_actual, validation_probabilities)
    save_threshold(tag, threshold)
    print(f"\nSelected threshold on validation data: {threshold:.4f}")

    actual = test_set.classes

    probabilities = model.predict(
        test_set,
        verbose=0,
    ).ravel()

    predictions = (probabilities >= threshold).astype(int)

    # ---------------- CLASSIFICATION REPORT ----------------

    print(f"\nClassification report " f"(threshold = {threshold:.4f}):")

    print(
        classification_report(
            actual,
            predictions,
            labels=[0, 1],
            target_names=names,
            zero_division=0,
        )
    )

    # ---------------- SENSITIVITY AND SPECIFICITY ----------------

    print(f"\nSensitivity and specificity " f"(positive class = '{names[1]}'):")

    comparison_thresholds = sorted(
        {threshold, 0.3},
        reverse=True,
    )

    for comparison_threshold in comparison_thresholds:
        threshold_predictions = (probabilities >= comparison_threshold).astype(int)

        sensitivity, specificity = sensitivity_specificity(
            actual,
            threshold_predictions,
        )

        print(
            f"Threshold {comparison_threshold:.2f}: "
            f"Sensitivity = {sensitivity:.3f}, "
            f"Specificity = {specificity:.3f}"
        )

    print(
        "\nIn a screening context, false negatives are "
        "important because a missed positive case may be "
        "more consequential than a false alarm. A lower "
        "threshold can increase sensitivity, but may "
        "also reduce specificity."
    )

    # ---------------- ACCURACY AND AUC ----------------

    accuracy = accuracy_score(
        actual,
        predictions,
    )

    accuracy_ci, auc_ci = bootstrap_ci(
        actual,
        probabilities,
        threshold,
    )

    print(
        f"\nAccuracy: {accuracy:.3f} "
        f"(95% CI: {accuracy_ci[0]:.3f} to "
        f"{accuracy_ci[1]:.3f})"
    )

    auc = roc_auc_score(
        actual,
        probabilities,
    )

    print(f"ROC-AUC: {auc:.3f} " f"(95% CI: {auc_ci[0]:.3f} to {auc_ci[1]:.3f})")

    # ---------------- CONFUSION MATRIX ----------------

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    )

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=names,
    ).plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title(f"PEXPO - Confusion Matrix ({tag})")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"confusion_matrix_{tag}.png",
        dpi=150,
    )

    if not args.no_show:
        plt.show()

    plt.close()

    # ---------------- ROC CURVE ----------------

    false_positive_rate, true_positive_rate, _ = roc_curve(
        actual,
        probabilities,
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"AUC = {auc:.3f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="grey",
        label="Random classifier",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title(f"PEXPO - ROC Curve ({tag})")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"roc_curve_{tag}.png",
        dpi=150,
    )

    if not args.no_show:
        plt.show()

    plt.close()

    # ---------------- MISCLASSIFIED IMAGES ----------------

    errors = pd.DataFrame(
        {
            "file": test_set.filenames,
            "actual": [names[index] for index in actual],
            "predicted": [names[index] for index in predictions],
            "score": probabilities.round(4),
        }
    )

    errors = errors[errors["actual"] != errors["predicted"]]

    errors.to_csv(
        OUTPUT_DIR / f"errors_{tag}.csv",
        index=False,
    )

    print(f"\nMisclassified images: {len(errors)}")

    print(f"Error report: outputs/errors_{tag}.csv")

    print(f"Evaluation figures saved in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
