"""Load a trained model and prepare images for plant disease classification."""

import json
from pathlib import Path

import numpy as np
from keras.models import load_model
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts/models/plant-disease-detection/model-160x160-rgb.keras"
LABELS_PATH = MODEL_PATH.with_suffix(".classes.json")
TRAIN_DIR = ROOT / "data/split/plant-disease-detection/train"


def load_classifier():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Train a model first."
        )
    if LABELS_PATH.is_file():
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    elif TRAIN_DIR.is_dir():
        # Keras flow_from_directory assigns indices in sorted directory order.
        labels = sorted(path.name for path in TRAIN_DIR.iterdir() if path.is_dir())
    else:
        raise FileNotFoundError(
            f"Class labels not found at {LABELS_PATH}, and the training folders are unavailable. "
            "Restore the original training folders or retrain the model."
        )
    if not isinstance(labels, list) or not all(
        isinstance(label, str) for label in labels
    ):
        raise ValueError("Class labels must be a JSON list of strings.")
    model = load_model(MODEL_PATH, compile=False)
    if model.output_shape[-1] != len(labels):
        raise ValueError("The number of class labels does not match the model output.")
    return model, labels


def predict_image(model, labels, image: Image.Image, top_k: int = 3):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((160, 160))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    scores = model.predict(np.expand_dims(pixels, axis=0), verbose=0)[0]
    indices = np.argsort(scores)[::-1][:top_k]
    return [(labels[index], float(scores[index])) for index in indices]
