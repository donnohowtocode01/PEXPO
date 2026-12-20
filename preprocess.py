"""One preprocessing function used by predict.py, app.py and gradcam.py.

Training reads images with Keras flow_from_directory, which converts to RGB
and resizes with NEAREST interpolation. We repeat exactly that here, so the
model sees the same kind of pixels at prediction time as it did in training.
"""

import numpy as np
from PIL import Image

from config import IMAGE_SIZE


def prepare_image(image):
    """PIL image -> float array of shape (1, 224, 224, 3), values 0-1."""
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
    array = np.asarray(image, dtype="float32") / 255.0
    return np.expand_dims(array, axis=0)


def load_image_array(source):
    """Path or file-like object -> model-ready array."""
    return prepare_image(Image.open(source))
