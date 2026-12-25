"""Classify slide images with a saved checkpoint. Optionally save Grad-CAM overlays."""
import argparse
import pathlib

import tensorflow as tf
from PIL import Image

from data import CLASSES, load_image
from evaluate import load_run
from gradcam import grad_cam, overlay


def classify(model: tf.keras.Model, image, threshold: float) -> tuple[float, str]:
    """OSCC probability and the label at the given threshold, for one image from data.load_image."""
    probability = float(model(tf.cast(image, tf.float32)[tf.newaxis], training=False)[0, 0])
    return probability, CLASSES[int(probability >= threshold)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify slide images with a saved checkpoint.")
    parser.add_argument("images", nargs="+", type=pathlib.Path)
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("models/best.keras"))
    parser.add_argument("--cam-dir", type=pathlib.Path, default=None,
                        help="also write a Grad-CAM overlay per image into this folder")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    threshold = float(load_run(args.model).get("threshold", 0.5))
    if args.cam_dir:
        args.cam_dir.mkdir(parents=True, exist_ok=True)

    print(f"threshold {threshold:.4f}")
    for path in args.images:
        image = load_image(str(path))
        probability, label = classify(model, image, threshold)
        print(f"{path.name}\tp(OSCC)={probability:.4f}\t{label}")
        if args.cam_dir:
            heat = overlay(image.numpy(), grad_cam(model, image))
            Image.fromarray(heat).save(args.cam_dir / f"{path.stem}_gradcam.png")

    print("Research code. Not a medical device and not a diagnosis.")


if __name__ == "__main__":
    main()
