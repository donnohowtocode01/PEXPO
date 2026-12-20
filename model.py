"""Model definitions: the baseline CNN and the MobileNetV2 transfer model."""

import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMAGE_SIZE

INPUT_SHAPE = IMAGE_SIZE + (3,)


def compile_model(model, learning_rate=1e-3):
    """Same loss and metrics for every model, so results are comparable."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_cnn():
    """Small CNN trained from scratch."""
    model = models.Sequential(
        [
            layers.Input(shape=INPUT_SHAPE),
            layers.Conv2D(32, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(64, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(128, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            # Drops whole feature maps, which suits convolution outputs.
            layers.SpatialDropout2D(0.3),
            # Averages each feature map to one number instead of Flatten.
            # This cuts the parameters from about 11 million to about 100k.
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="pexpo_cnn",
    )
    return compile_model(model)


def build_transfer(weights="imagenet"):
    """MobileNetV2 base (frozen) with a small classification head.

    The model accepts 0-1 pixels like the baseline CNN. A Rescaling layer
    inside the model converts them to the -1..1 range MobileNetV2 expects,
    so predict.py, evaluate.py and the app need no special case.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE, include_top=False, weights=weights
    )
    base.trainable = False

    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="pexpo_mobilenet")
    return compile_model(model), base
