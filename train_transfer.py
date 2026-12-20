"""Train a MobileNetV2 transfer-learning model.

Stage 1: Train the classification head with the base frozen.
Stage 2: Fine-tune selected layers with a smaller learning rate.

Usage:
    python train_transfer.py
    python train_transfer.py --epochs 10 --fine-tune-epochs 10
    python train_transfer.py --weights none
"""

import argparse

import tensorflow as tf

from config import (
    TRANSFER_MODEL_PATH,
    ensure_dirs,
    set_seed,
)

from data import (
    get_class_weights,
    get_generators,
    print_class_counts,
    save_class_indices,
)

from model import (
    build_transfer,
    compile_model,
)

from utils import save_history


def parse_args():

    parser = argparse.ArgumentParser(description="Train the PEXPO MobileNetV2 model.")

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--weights",
        default="imagenet",
        choices=["imagenet", "none"],
    )

    return parser.parse_args()


def make_callbacks(best_so_far=None):

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(TRANSFER_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            initial_value_threshold=best_so_far,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]


def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Training epochs must be at least 1.")

    if args.fine_tune_epochs < 0:
        raise ValueError("Fine-tuning epochs cannot be negative.")

    if args.unfreeze_layers < 1:
        raise ValueError("At least one layer must be selected for fine-tuning.")

    tf.keras.backend.clear_session()
    set_seed()
    ensure_dirs()

    # ---------------- LOAD DATA ----------------

    training_set, validation_set, _ = get_generators()

    print_class_counts(
        "Training",
        training_set,
    )

    print_class_counts(
        "Validation",
        validation_set,
    )

    save_class_indices(training_set)

    class_weights = get_class_weights(training_set)

    print("\nClass weights:")
    print(class_weights)

    # ---------------- BUILD MODEL ----------------

    weights = None if args.weights == "none" else args.weights

    model, base = build_transfer(weights=weights)

    model.summary()

    # ---------------- STAGE 1 ----------------

    print("\nStage 1: Training the classification head.")

    history1 = model.fit(
        training_set,
        validation_data=validation_set,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(),
    )

    history = {key: list(values) for key, values in history1.history.items()}

    best_val_loss = min(history1.history["val_loss"])

    # ---------------- STAGE 2 ----------------

    if args.fine_tune_epochs > 0:

        print("\nStage 2: Fine-tuning the MobileNetV2 base.")

        base.trainable = True

        # Make sure the requested number does not
        # exceed the available number of layers.
        unfreeze_count = min(
            args.unfreeze_layers,
            len(base.layers),
        )

        # Freeze earlier layers.
        for layer in base.layers[:-unfreeze_count]:
            layer.trainable = False

        # Keep BatchNormalization layers frozen.
        for layer in base.layers:

            if isinstance(
                layer,
                tf.keras.layers.BatchNormalization,
            ):
                layer.trainable = False

        # Recompile after changing trainable layers.
        compile_model(
            model,
            learning_rate=1e-5,
        )

        print(f"Unfreezing the last {unfreeze_count} " "MobileNetV2 layers.")

        history2 = model.fit(
            training_set,
            validation_data=validation_set,
            epochs=args.fine_tune_epochs,
            class_weight=class_weights,
            callbacks=make_callbacks(best_so_far=best_val_loss),
        )

        # Combine both stages for plotting.
        for key, values in history2.history.items():

            history.setdefault(
                key,
                [],
            ).extend(values)

    # ---------------- SAVE HISTORY ----------------

    save_history(
        history,
        "training_history_transfer.json",
    )

    # Load the lowest-validation-loss checkpoint saved across both stages.
    if TRANSFER_MODEL_PATH.exists():
        tf.keras.models.load_model(TRANSFER_MODEL_PATH)

    print("\nTransfer learning training complete.")

    print(f"Best model checkpoint: {TRANSFER_MODEL_PATH}")

    print("\nNext steps:")

    print(
        "1. python plot_history.py " "--history outputs/training_history_transfer.json"
    )

    print("2. python evaluate.py " "--model models/pexpo_mobilenet.keras")


if __name__ == "__main__":
    main()
