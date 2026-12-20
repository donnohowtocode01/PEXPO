"""Train the separate MRI input validator from a three-way held-out dataset.

Non-MRI examples belong under:
    data/mri_validation/{train,validation,test}/non_mri/
with subfolders named dashboards, charts, documents, screenshots,
photographs, and other_medical. Brain MRI positives come from the matching
existing data/{train,val,test}/yes and no folders.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import (
    BATCH_SIZE,
    MRI_VALIDATION_DATA_DIR,
    MRI_VALIDATOR_METADATA_PATH,
    MRI_VALIDATOR_MODEL_PATH,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
    ensure_dirs,
)
from mri_validation import (
    MAX_FALSE_ACCEPT_RATE,
    MAX_FALSE_REJECT_RATE,
    VALIDATION_CATEGORIES,
    VALIDATOR_ARTIFACT_VERSION,
    VALIDATOR_CLASS_ORDER,
    build_mri_validator,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MRI_SPLITS = {
    "train": TRAIN_DIR,
    "validation": VAL_DIR,
    "test": TEST_DIR,
}
MINIMUM_TRAIN_PER_CLASS = 100
MINIMUM_HOLDOUT_BRAIN_MRI = 30
MINIMUM_HOLDOUT_NON_MRI = 300
MINIMUM_HOLDOUT_PER_CATEGORY = 30
SEED = 42


def _images_in(folder):
    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _collect_splits():
    split_data = {}
    seen_hashes = {}
    for split, mri_root in MRI_SPLITS.items():
        brain_mri = _images_in(mri_root / "yes") + _images_in(mri_root / "no")
        negative_root = MRI_VALIDATION_DATA_DIR / split / "non_mri"
        non_mri = _images_in(negative_root)
        category_counts = {
            category: len(_images_in(negative_root / category))
            for category in VALIDATION_CATEGORIES
        }
        split_data[split] = {
            "brain_mri": brain_mri,
            "non_mri": non_mri,
            "category_counts": category_counts,
            "negative_root": negative_root,
        }

    errors = []
    for split, data in split_data.items():
        if not data["brain_mri"]:
            errors.append(f"{split}: no brain MRI images found in the existing split.")
        if not data["non_mri"]:
            errors.append(f"{split}: no images found under {data['negative_root']}.")
        missing_categories = [
            category
            for category, count in data["category_counts"].items()
            if count == 0
        ]
        if missing_categories:
            errors.append(
                f"{split}: missing non-MRI categories: "
                + ", ".join(missing_categories)
            )
        if split == "train":
            if len(data["brain_mri"]) < MINIMUM_TRAIN_PER_CLASS:
                errors.append(
                    f"train: need at least {MINIMUM_TRAIN_PER_CLASS} brain MRIs."
                )
            if len(data["non_mri"]) < MINIMUM_TRAIN_PER_CLASS:
                errors.append(
                    f"train: need at least {MINIMUM_TRAIN_PER_CLASS} non-MRI images."
                )
        else:
            if len(data["brain_mri"]) < MINIMUM_HOLDOUT_BRAIN_MRI:
                errors.append(
                    f"{split}: need at least {MINIMUM_HOLDOUT_BRAIN_MRI} brain MRIs."
                )
            if len(data["non_mri"]) < MINIMUM_HOLDOUT_NON_MRI:
                errors.append(
                    f"{split}: need at least {MINIMUM_HOLDOUT_NON_MRI} non-MRI images."
                )
            sparse_categories = [
                category
                for category, count in data["category_counts"].items()
                if count < MINIMUM_HOLDOUT_PER_CATEGORY
            ]
            if sparse_categories:
                errors.append(
                    f"{split}: need at least {MINIMUM_HOLDOUT_PER_CATEGORY} images "
                    "in each non-MRI category; insufficient: "
                    + ", ".join(sparse_categories)
                )

        for path in data["brain_mri"] + data["non_mri"]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous_split = seen_hashes.get(digest)
            if previous_split is not None and previous_split != split:
                errors.append(
                    f"Duplicate image content leaks across {previous_split} and "
                    f"{split}: {path}"
                )
            seen_hashes[digest] = split

    if errors:
        raise ValueError(
            "MRI validator dataset is incomplete or leaks across splits:\n- "
            + "\n- ".join(errors)
        )
    return split_data


def _dataset(paths, labels, shuffle):
    path_values = np.asarray([str(path) for path in paths], dtype=str)
    label_values = np.asarray(labels, dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((path_values, label_values))
    if shuffle:
        dataset = dataset.shuffle(
            len(path_values),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def decode_image(path, label):
        encoded = tf.io.read_file(path)
        image = tf.io.decode_image(encoded, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(
            image,
            (224, 224),
            method=tf.image.ResizeMethod.NEAREST_NEIGHBOR,
        )
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    return (
        dataset.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


def _make_split_dataset(split_data, split, shuffle):
    data = split_data[split]
    paths = data["non_mri"] + data["brain_mri"]
    labels = [0] * len(data["non_mri"]) + [1] * len(data["brain_mri"])
    dataset = _dataset(paths, labels, shuffle)
    return dataset, np.asarray(labels, dtype=np.int32), paths


def _rates(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int32)
    accepted = np.asarray(scores) >= threshold
    negative_count = int(np.sum(labels == 0))
    positive_count = int(np.sum(labels == 1))
    false_accepts = int(np.sum(accepted & (labels == 0)))
    false_rejections = int(np.sum(~accepted & (labels == 1)))
    return {
        "false_accepts": false_accepts,
        "false_rejections": false_rejections,
        "false_accept_rate": false_accepts / negative_count,
        "false_reject_rate": false_rejections / positive_count,
        "non_mri_count": negative_count,
        "brain_mri_count": positive_count,
    }


def _calibrate_threshold(labels, scores):
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    negative_scores = np.sort(scores[labels == 0])
    positive_scores = np.sort(scores[labels == 1])
    candidates = np.unique(np.concatenate((scores, [1.000001])))
    feasible = []
    for threshold in candidates:
        false_accept_rate = (
            len(negative_scores)
            - np.searchsorted(negative_scores, threshold, side="left")
        ) / len(negative_scores)
        false_reject_rate = (
            np.searchsorted(positive_scores, threshold, side="left")
            / len(positive_scores)
        )
        if (
            false_accept_rate <= MAX_FALSE_ACCEPT_RATE
            and false_reject_rate <= MAX_FALSE_REJECT_RATE
        ):
            feasible.append((float(threshold), false_accept_rate, false_reject_rate))
    if not feasible:
        raise ValueError(
            "No validation threshold meets both the 1% false-accept and 10% "
            "false-reject limits. No validator artifact was saved."
        )
    threshold, false_accept_rate, false_reject_rate = min(
        feasible,
        key=lambda candidate: candidate[0],
    )
    return threshold, {
        "false_accepts": int(round(false_accept_rate * len(negative_scores))),
        "false_rejections": int(round(false_reject_rate * len(positive_scores))),
        "false_accept_rate": float(false_accept_rate),
        "false_reject_rate": float(false_reject_rate),
        "non_mri_count": len(negative_scores),
        "brain_mri_count": len(positive_scores),
    }


def _score_dataset(model, dataset):
    return np.asarray(model.predict(dataset, verbose=0)).reshape(-1)


def _test_metrics_by_category(data, test_labels, test_scores, threshold):
    metrics = _rates(test_labels, test_scores, threshold)
    categories = {}
    for category in VALIDATION_CATEGORIES:
        category_paths = set(_images_in(data["negative_root"] / category))
        indices = [
            index
            for index, path in enumerate(data["non_mri"])
            if path in category_paths
        ]
        false_accepts = sum(test_scores[index] >= threshold for index in indices)
        categories[category] = {
            "count": len(indices),
            "false_accepts": int(false_accepts),
            "false_accept_rate": (
                float(false_accepts / len(indices)) if indices else None
            ),
        }
    metrics["non_mri_categories"] = categories
    return metrics


def _save_artifacts(model, metadata):
    ensure_dirs()
    candidate_path = MRI_VALIDATOR_MODEL_PATH.with_name(
        "pexpo_mri_validator.candidate.keras"
    )
    candidate_metadata = MRI_VALIDATOR_METADATA_PATH.with_name(
        "pexpo_mri_validator.candidate.json"
    )
    model.save(candidate_path)
    digest = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    metadata["model_sha256"] = digest
    candidate_metadata.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(candidate_path, MRI_VALIDATOR_MODEL_PATH)
    os.replace(candidate_metadata, MRI_VALIDATOR_METADATA_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Train and hold out a separate PEXPO brain-MRI input validator."
    )
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    split_data = _collect_splits()
    train_dataset, train_labels, _ = _make_split_dataset(
        split_data, "train", shuffle=True
    )
    validation_dataset, validation_labels, _ = _make_split_dataset(
        split_data, "validation", shuffle=False
    )
    test_dataset, test_labels, _ = _make_split_dataset(
        split_data, "test", shuffle=False
    )

    counts = np.bincount(train_labels, minlength=2)
    class_weights = {
        index: float(len(train_labels) / (2 * count))
        for index, count in enumerate(counts)
    }
    tf.keras.utils.set_random_seed(SEED)
    model = build_mri_validator()
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )

    validation_scores = _score_dataset(model, validation_dataset)
    threshold, validation_metrics = _calibrate_threshold(
        validation_labels,
        validation_scores,
    )
    brain_mri_scores = validation_scores[validation_labels == 1]
    reject_threshold = min(
        float(np.quantile(brain_mri_scores, 0.05)),
        float(np.nextafter(threshold, -np.inf)),
    )
    test_scores = _score_dataset(model, test_dataset)
    test_metrics = _test_metrics_by_category(
        split_data["test"],
        test_labels,
        test_scores,
        threshold,
    )
    report = {
        "thresholds": {
            "accept": threshold,
            "reject": reject_threshold,
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "targets": {
            "false_accept_rate": MAX_FALSE_ACCEPT_RATE,
            "false_reject_rate": MAX_FALSE_REJECT_RATE,
        },
    }
    print(json.dumps(report, indent=2))

    if (
        test_metrics["false_accept_rate"] > MAX_FALSE_ACCEPT_RATE
        or test_metrics["false_reject_rate"] > MAX_FALSE_REJECT_RATE
    ):
        raise SystemExit(
            "Held-out test results exceed the deployment limits; "
            "no validator artifact was saved."
        )

    metadata = {
        "artifact_version": VALIDATOR_ARTIFACT_VERSION,
        "class_order": list(VALIDATOR_CLASS_ORDER),
        "positive_class": "brain_mri",
        "ready_for_use": True,
        "thresholds": report["thresholds"],
        "validation": validation_metrics,
        "test": test_metrics,
        "negative_categories": list(VALIDATION_CATEGORIES),
        "training_data": {
            split: {
                "brain_mri_count": len(data["brain_mri"]),
                "non_mri_count": len(data["non_mri"]),
                "non_mri_categories": data["category_counts"],
            }
            for split, data in split_data.items()
        },
    }
    _save_artifacts(model, metadata)
    print(f"Saved separate MRI input validator to {MRI_VALIDATOR_MODEL_PATH}")


if __name__ == "__main__":
    main()
