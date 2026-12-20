"""Predict the dataset class for one image.

Usage: python predict.py path/to/image.jpg [--model models/pexpo_cnn.keras]
"""

import argparse
from pathlib import Path

import tensorflow as tf

from config import CLASS_PATH, CNN_MODEL_PATH
from data import load_class_names
from preprocess import load_image_array
from utils import load_threshold


def predict_image(image_path, model_path=CNN_MODEL_PATH):
    model_path = Path(model_path)
    image_path = Path(image_path)

    if not model_path.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Model files not found. Run train.py first.")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names()
    threshold = load_threshold(model_path)

    image_array = load_image_array(image_path)
    score = float(model.predict(image_array, verbose=0)[0][0])

    # The sigmoid output is the model's score for class index 1.
    predicted_index = 1 if score >= threshold else 0

    print(f"\nImage: {image_path.name}")
    print(f"Predicted class: {class_names[predicted_index]}")
    print(f"Raw score for '{class_names[1]}': {score:.4f}")
    print("Reminder: experimental model output, not a medical diagnosis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=str(CNN_MODEL_PATH))
    args = parser.parse_args()
    predict_image(args.image, args.model)
