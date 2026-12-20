"""Grad-CAM visualisation for PEXPO's baseline and transfer models."""

import argparse
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

from config import CNN_MODEL_PATH, OUTPUT_DIR, ensure_dirs
from data import load_class_names
from preprocess import prepare_image
from utils import load_threshold


class GradCAMResult(NamedTuple):
    heatmap: np.ndarray
    colored_heatmap: np.ndarray
    overlay: np.ndarray
    target_layer: str


def _colorize(heatmap):
    colors = matplotlib.colormaps["jet"](heatmap)[..., :3]
    return np.uint8(np.clip(colors * 255, 0, 255))


def make_attention_legend(width=256, height=18):
    gradient = np.tile(np.linspace(0, 1, width, dtype=np.float32), (height, 1))
    return _colorize(gradient)


def _find_backbone(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and any(
            isinstance(child, tf.keras.layers.Conv2D) for child in layer.layers
        ):
            return layer
    return None


def generate_gradcam(model, image_array, original_image, class_index):
    """Return a class-specific Grad-CAM map, color map, and image overlay."""
    if class_index not in (0, 1):
        raise ValueError("Grad-CAM class index must be 0 or 1.")

    image_tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
    if image_tensor.shape.rank != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects one preprocessed image.")
    if model.output_shape[-1] != 1:
        raise ValueError("Grad-CAM currently supports binary PEXPO models only.")

    backbone = _find_backbone(model)
    if backbone is None:
        convolution_layers = [
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]
        if not convolution_layers:
            raise ValueError("The selected model has no convolutional layer.")

        target_layer = convolution_layers[-1]
        with tf.GradientTape() as tape:
            tape.watch(image_tensor)
            output = image_tensor
            conv_outputs = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                if isinstance(
                    layer,
                    (tf.keras.layers.Dropout, tf.keras.layers.SpatialDropout2D),
                ):
                    output = layer(output, training=False)
                else:
                    output = layer(output)
                if layer is target_layer:
                    conv_outputs = output

            if conv_outputs is None:
                raise ValueError("Could not access the target convolutional layer.")
            class_score = (
                output[:, 0]
                if class_index == 1
                else 1.0 - output[:, 0]
            )
    else:
        convolution_layers = [
            layer
            for layer in backbone.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]
        if not convolution_layers:
            raise ValueError("The selected model backbone has no convolutional layer.")

        target_layer = next(
            (
                layer
                for layer in reversed(backbone.layers)
                if isinstance(layer, tf.keras.layers.ReLU)
                and layer.name == "out_relu"
            ),
            convolution_layers[-1],
        )
        feature_model = tf.keras.Model(
            backbone.inputs,
            [target_layer.output, backbone.output],
        )
        backbone_index = next(
            index for index, layer in enumerate(model.layers) if layer is backbone
        )
        prefix_layers = model.layers[1:backbone_index]
        head_layers = model.layers[backbone_index + 1 :]

        with tf.GradientTape() as tape:
            tape.watch(image_tensor)
            backbone_input = image_tensor
            for layer in prefix_layers:
                backbone_input = layer(backbone_input)

            conv_outputs, head_output = feature_model(
                backbone_input,
                training=False,
            )
            tape.watch(conv_outputs)
            for layer in head_layers:
                if isinstance(layer, tf.keras.layers.Dropout):
                    head_output = layer(head_output, training=False)
                else:
                    head_output = layer(head_output)

            class_score = (
                head_output[:, 0]
                if class_index == 1
                else 1.0 - head_output[:, 0]
            )

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise ValueError("Could not calculate model attention for this image.")

    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(
        tf.reduce_sum(conv_outputs[0] * channel_weights[0], axis=-1)
    )
    heatmap = tf.debugging.check_numerics(heatmap, "Grad-CAM produced invalid values.")
    maximum = tf.reduce_max(heatmap)
    if float(maximum) <= np.finfo(np.float32).tiny:
        raise ValueError("The model did not produce a usable attention map.")

    heatmap = heatmap / maximum
    heatmap = tf.image.resize(
        heatmap[tf.newaxis, ..., tf.newaxis],
        (original_image.height, original_image.width),
        method="bilinear",
    )[0, ..., 0]
    heatmap = np.clip(heatmap.numpy(), 0.0, 1.0)

    colored_heatmap = _colorize(heatmap)
    original = np.asarray(original_image.convert("RGB"), dtype=np.float32)
    overlay = np.uint8(
        np.clip(original * 0.55 + colored_heatmap.astype(np.float32) * 0.45, 0, 255)
    )

    return GradCAMResult(
        heatmap=heatmap,
        colored_heatmap=colored_heatmap,
        overlay=overlay,
        target_layer=target_layer.name,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate a PEXPO Grad-CAM image.")
    parser.add_argument("image")
    parser.add_argument("--model", default=str(CNN_MODEL_PATH))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names()
    image = Image.open(args.image).convert("RGB")
    image_array = prepare_image(image)

    score = float(model.predict(image_array, verbose=0)[0][0])
    class_index = 1 if score >= load_threshold(model_path) else 0
    result = generate_gradcam(model, image_array, image, class_index)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("Original MRI")
    axes[1].imshow(result.colored_heatmap)
    axes[1].set_title("Model attention")
    axes[2].imshow(result.overlay)
    axes[2].set_title("Attention overlay")
    for axis in axes:
        axis.axis("off")

    figure.text(
        0.5,
        0.02,
        f"Prediction: {class_names[class_index]}. "
        "Model attention is not a tumour boundary or medical finding.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))

    output_path = OUTPUT_DIR / f"gradcam_{Path(args.image).stem}.png"
    figure.savefig(output_path, dpi=150)
    if not args.no_show:
        plt.show()
    plt.close(figure)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
