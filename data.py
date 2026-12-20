"""Data loading shared by train.py and train_transfer.py."""

import json

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    BATCH_SIZE,
    CLASS_PATH,
    IMAGE_SIZE,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)


def check_folders():
    for folder in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if not folder.exists():
            raise FileNotFoundError(
                f"{folder} not found. Put the raw images in data/raw/yes and "
                "data/raw/no, then run: python make_split.py"
            )


def get_generators(batch_size=BATCH_SIZE):
    """Return (training_set, validation_set, test_set).

    Only the training images are augmented. Validation and test images are
    just rescaled, so their scores are not distorted by random changes.
    """
    check_folders()

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        zoom_range=0.1,
        brightness_range=(0.9, 1.1),
        horizontal_flip=True,
    )
    plain_datagen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(
        target_size=IMAGE_SIZE,
        class_mode="binary",
        interpolation="nearest",
    )
    training_set = train_datagen.flow_from_directory(
        str(TRAIN_DIR), batch_size=batch_size, shuffle=True, seed=SEED, **common
    )
    validation_set = plain_datagen.flow_from_directory(
        str(VAL_DIR), batch_size=batch_size, shuffle=False, **common
    )
    test_set = plain_datagen.flow_from_directory(
        str(TEST_DIR), batch_size=16, shuffle=False, **common
    )

    if not (
        training_set.class_indices
        == validation_set.class_indices
        == test_set.class_indices
    ):
        raise ValueError("train, val and test folders have different classes")

    return training_set, validation_set, test_set


def print_class_counts(name, dataset):
    names = {index: label for label, index in dataset.class_indices.items()}
    counts = np.bincount(dataset.classes, minlength=len(names))
    text = ", ".join(f"{names[i]}={counts[i]}" for i in range(len(names)))
    print(f"{name}: {text}")


def get_class_weights(training_set):
    """Give the rarer class a bigger weight so the model does not ignore it."""
    labels = training_set.classes
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def save_class_indices(dataset):
    """Save the label order so predict.py and the app use the same one."""
    CLASS_PATH.parent.mkdir(exist_ok=True)
    with open(CLASS_PATH, "w") as file:
        json.dump(dataset.class_indices, file, indent=4)
    print("Class mapping:", dataset.class_indices)


def load_class_names():
    """Return class names ordered by index, e.g. ['no', 'yes']."""
    with open(CLASS_PATH, "r") as file:
        class_indices = json.load(file)
    return [
        name for name, _ in sorted(class_indices.items(), key=lambda item: int(item[1]))
    ]
