"""Create train, validation and test folders from labelled images.

Expected input:
    data/raw/no/
    data/raw/yes/

Output:
    data/train/no/
    data/train/yes/
    data/val/no/
    data/val/yes/
    data/test/no/
    data/test/yes/

The split is random, stratified and reproducible.

IMPORTANT:
This splits by image, not patient. If multiple images belong to
the same patient, they may appear in different splits. This can
cause data leakage and overly optimistic evaluation results.

If patient IDs are available, split by patient instead.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

from config import (
    RAW_DIR,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def parse_args():

    parser = argparse.ArgumentParser(
        description="Create reproducible stratified dataset splits."
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=RAW_DIR,
    )

    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing train, val and test folders first.",
    )

    return parser.parse_args()


def collect_files(source):

    files = []
    labels = []

    class_folders = sorted(path for path in source.iterdir() if path.is_dir())

    for class_dir in class_folders:

        class_files = [
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        for path in sorted(class_files):

            files.append(path)
            labels.append(class_dir.name)

    return files, labels


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_files(files, labels):
    """Keep one copy of each image and remove cross-class conflicts."""
    groups = {}
    for path, label in zip(files, labels):
        groups.setdefault(sha256_file(path), []).append((path, label))

    unique_files = []
    unique_labels = []
    duplicate_count = 0
    conflicting_count = 0

    for paths_and_labels in groups.values():
        distinct_labels = {label for _, label in paths_and_labels}
        if len(distinct_labels) > 1:
            conflicting_count += len(paths_and_labels)
            continue

        path, label = paths_and_labels[0]
        unique_files.append(path)
        unique_labels.append(label)
        duplicate_count += len(paths_and_labels) - 1

    if duplicate_count:
        print(f"Removed {duplicate_count} duplicate image(s).")
    if conflicting_count:
        print(
            f"Removed {conflicting_count} image(s) involved in "
            "cross-class duplicate conflicts."
        )

    return unique_files, unique_labels


def copy_files(files, labels, target_dir):

    for path, label in zip(files, labels):

        destination = target_dir / label

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            path,
            destination / path.name,
        )


def validate_dataset(files, labels):

    classes = sorted(set(labels))

    if len(classes) != 2:

        raise ValueError("Expected exactly two class folders. " f"Found: {classes}")

    for class_name in classes:

        count = labels.count(class_name)

        if count < 3:

            raise ValueError(
                f"Class '{class_name}' has only {count} images. "
                "At least 3 images per class are needed for "
                "a basic train/validation/test split."
            )

    if not files:

        raise ValueError("No supported image files were found.")

    return classes


def main():

    args = parse_args()

    if not args.source.exists():

        raise FileNotFoundError(f"{args.source} does not exist.")

    if not 0 < args.val_size < 1:

        raise ValueError("Validation size must be between 0 and 1.")

    if not 0 < args.test_size < 1:

        raise ValueError("Test size must be between 0 and 1.")

    if args.val_size + args.test_size >= 1:

        raise ValueError("Validation size + test size must be less than 1.")

    targets = (
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
    )

    existing = [folder for folder in targets if folder.exists()]

    if existing and not args.overwrite:

        raise SystemExit(
            "One or more split folders already exist. "
            "Use --overwrite to rebuild them."
        )

    files, labels = collect_files(args.source)

    files, labels = deduplicate_files(files, labels)

    classes = validate_dataset(
        files,
        labels,
    )

    # First, separate the test dataset.
    rest_files, test_files, rest_labels, test_labels = train_test_split(
        files,
        labels,
        test_size=args.test_size,
        stratify=labels,
        random_state=args.seed,
    )

    # Calculate validation proportion relative to
    # the remaining train + validation images.
    relative_val_size = args.val_size / (1 - args.test_size)

    train_files, val_files, train_labels, val_labels = train_test_split(
        rest_files,
        rest_labels,
        test_size=relative_val_size,
        stratify=rest_labels,
        random_state=args.seed,
    )

    # Check that every class is present in all splits.
    for split_name, split_labels in (
        ("train", train_labels),
        ("validation", val_labels),
        ("test", test_labels),
    ):

        missing = set(classes) - set(split_labels)

        if missing:

            raise ValueError(f"{split_name} split is missing classes: {missing}")

    # Only delete old folders after successful split calculation.
    if args.overwrite:

        for folder in targets:

            if folder.exists():
                shutil.rmtree(folder)

    # Copy the images.
    copy_files(
        train_files,
        train_labels,
        TRAIN_DIR,
    )

    copy_files(
        val_files,
        val_labels,
        VAL_DIR,
    )

    copy_files(
        test_files,
        test_labels,
        TEST_DIR,
    )

    # ---------------- SUMMARY ----------------

    print("\nDataset split completed successfully.")

    for name, split_labels in (
        ("Train", train_labels),
        ("Validation", val_labels),
        ("Test", test_labels),
    ):

        counts = {class_name: split_labels.count(class_name) for class_name in classes}

        print(f"{name}: {len(split_labels)} images | {counts}")

    print("\nSplit percentages:")

    total = len(files)

    print(f"Train: {len(train_files) / total * 100:.1f}%")

    print(f"Validation: {len(val_files) / total * 100:.1f}%")

    print(f"Test: {len(test_files) / total * 100:.1f}%")

    if len(test_files) < 100:

        print(
            "\nWARNING: The test dataset has fewer than "
            "100 images. Interpret performance metrics "
            "with caution."
        )


if __name__ == "__main__":
    main()
