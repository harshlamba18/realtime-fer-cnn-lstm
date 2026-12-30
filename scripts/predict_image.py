"""Predict the facial expression of the largest detected face in one photo.

From the project root:
    uv run python -m scripts.predict_image --image assets/test_images/hap1.webp
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "reports" / "config.json"
MODEL = ROOT / "models" / "static_cnn.keras"
EXP7_SHA256 = "d84af9defbbd15f483cafab182dbafe3658099ef414e900c5cbc253b11fbcac0"
EXP7_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def read_photo(path: Path) -> np.ndarray:
    """Honor camera orientation before finding the face."""
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as photo:
            return np.array(ImageOps.exif_transpose(photo).convert("RGB"))
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot read image {path.name}: {exc}") from exc


def predict(original: np.ndarray) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Return the RGB image supplied to the CNN and its top three scores."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("emotion_labels") != EXP7_LABELS
            or config.get("image_size") != [224, 224]):
        raise ValueError("Check emotion_labels and image_size in reports/config.json.")

    # An older checkpoint with the same filename gives different predictions.
    with MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != EXP7_SHA256:
            raise ValueError("Replace models/static_cnn.keras with the verified Experiment 7 file.")

    # Set these before loading the detector, TensorFlow or Keras.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from src.face_detector import FaceDetectorWrapper

    # The detector expects OpenCV BGR and returns RGB. Its defaults apply
    # 15% padding and level the eyes only at absolute tilts of 10 degrees or more.
    bgr = np.ascontiguousarray(original[:, :, ::-1])
    with FaceDetectorWrapper() as detector:
        crop = detector.detect_and_crop(bgr)
    if crop is None:
        raise ValueError("No face detected. Try a closer, well-lit photo.")

    import keras
    import tensorflow as tf

    # The saved CNN includes MobileNetV2 preprocessing. Keep pixels in [0, 255].
    image = tf.image.resize(crop.astype(np.float32), config["image_size"])
    model = keras.models.load_model(MODEL, compile=False)
    if not callable(model):
        raise TypeError("Unable to load the static CNN.")

    labels = config["emotion_labels"]
    outputs = np.asarray(model(image[None, ...], training=False))
    if outputs.shape != (1, len(labels)) or not np.isfinite(outputs).all():
        raise ValueError("Unexpected CNN output. Expected seven finite scores.")
    scores = outputs[0]
    order = np.argsort(-scores)[:3]
    top_three = [(labels[i], float(scores[i])) for i in order]
    return np.asarray(image), top_three


def show_preview(original: np.ndarray, processed: np.ndarray,
                 predictions: list[tuple[str, float]]) -> None:
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    left.imshow(original)
    left.set_title("Original photo")
    right.imshow(np.clip(processed / 255.0, 0, 1))
    right.set_title("CNN input (224 × 224)")
    for panel in (left, right):
        panel.axis("off")
    best, score = predictions[0]
    fig.suptitle(f"{best}  {score:.2%}", fontsize=16, fontweight="bold")
    plt.show()
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify the largest face in a photo on CPU.")
    parser.add_argument("--image", required=True, type=Path, help="Path to a local photo")
    parser.add_argument("--no-show", action="store_true", help="Print scores without a preview")
    args = parser.parse_args()

    try:
        original = read_photo(args.image.expanduser())
        processed, predictions = predict(original)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nTop 3 predictions for {args.image.name}")
    for rank, (label, score) in enumerate(predictions, start=1):
        print(f"{rank}. {label:<10} {score:7.2%}")
    if not args.no_show:
        show_preview(original, processed, predictions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
