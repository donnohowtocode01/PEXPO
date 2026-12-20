"""Train the baseline CNN.

Usage:
    python train.py
    python train.py --epochs 30
"""

import argparse

import tensorflow as tf

from config import (
    CNN_MODEL_PATH,
    ensure_dirs,
    set_seed,
)

from data import (
    get_class_weights,
    get_generators,
    print_class_counts,
    save_class_indices,
)

from model import build_cnn
from utils import save_history


def parse_args():

    parser = argparse.ArgumentParser(description="Train the PEXPO baseline CNN.")

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    tf.keras.backend.clear_session()
    set_seed()
    ensure_dirs()

    # ---------------- LOAD THE DATA ----------------

    training_set, validation_set, _ = get_generators()

    print_class_counts(
        "Training",
        training_set,
    )

    print_class_counts(
        "Validation",
        validation_set,
    )

    # Save the class ordering for prediction and evaluation.
    save_class_indices(training_set)

    class_weights = get_class_weights(training_set)

    print("\nClass weights:")
    print(class_weights)

    # ---------------- BUILD THE MODEL ----------------

    cnn = build_cnn()

    cnn.summary()

    # ---------------- CALLBACKS ----------------

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CNN_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # ---------------- TRAIN ----------------

    history = cnn.fit(
        training_set,
        validation_data=validation_set,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Save the history for plotting later.
    save_history(
        history.history,
        "training_history.json",
    )

    print("\nTraining complete.")

    print(f"Best model checkpoint: {CNN_MODEL_PATH}")

    print("\nNext steps:")

    print("1. python plot_history.py")

    print("2. python evaluate.py")


if __name__ == "__main__":
    main()
