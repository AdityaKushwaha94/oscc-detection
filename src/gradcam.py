"""
Grad-CAM: where in the slide the evidence for OSCC comes from.

As a script, renders a panel of test images (confident hits and the worst
misses) with their heatmaps, for results/<name>/gradcam.png.
"""
import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from backbones import BACKBONES, get_backbone
from data import CLASSES, DATA_DIR, IMG_SIZE, list_split, load_image
from evaluate import load_run

plt.switch_backend("Agg")


def grad_cam(model: tf.keras.Model, image) -> np.ndarray:
    """
    Heatmap in 0..1 at IMG_SIZE for one image from data.load_image.

    Gradients are taken of the OSCC logit, not the sigmoid output, so a confident
    prediction does not flatten the map. Bright regions push towards OSCC.
    """
    base = get_backbone(model)
    spec = BACKBONES[base.name]
    features = tf.keras.Model(base.input, [base.get_layer(spec.cam_layer).output, base.output])
    dense = next(layer for layer in reversed(model.layers) if isinstance(layer, tf.keras.layers.Dense))

    batch = spec.preprocess(tf.cast(image, tf.float32)[tf.newaxis])
    with tf.GradientTape() as tape:
        tape.watch(batch)
        conv_maps, top = features(batch, training=False)
        pooled = tf.reduce_mean(top, axis=(1, 2))
        logit = tf.matmul(pooled, dense.kernel) + dense.bias
    gradients = tape.gradient(logit, conv_maps)
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(channel_weights * conv_maps, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., tf.newaxis], IMG_SIZE)[..., 0].numpy()


def overlay(image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the heatmap over the image. Returns uint8 RGB."""
    heat = plt.get_cmap("jet")(cam)[..., :3] * 255.0
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


def pick_examples(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, per_kind: int) -> list[tuple[str, int]]:
    """Most confident correct calls and the worst mistakes, as (kind, row index)."""
    y_pred = (y_prob >= threshold).astype(int)
    kinds = {
        "true OSCC": (y_true == 1) & (y_pred == 1),
        "true normal": (y_true == 0) & (y_pred == 0),
        "missed OSCC": (y_true == 1) & (y_pred == 0),
        "false alarm": (y_true == 0) & (y_pred == 1),
    }
    picked = []
    for kind, mask in kinds.items():
        rows = np.flatnonzero(mask)
        confidence = y_prob[rows] if kind in ("true OSCC", "false alarm") else 1 - y_prob[rows]
        picked += [(kind, int(row)) for row in rows[np.argsort(-confidence)][:per_kind]]
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM panel for a saved checkpoint.")
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("models/best.keras"))
    parser.add_argument("--data", default=DATA_DIR)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="output image; default results/<model file name>/gradcam.png")
    parser.add_argument("--per-kind", type=int, default=2)
    args = parser.parse_args()

    out = args.out or pathlib.Path("results") / args.model.stem / "gradcam.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(args.model)
    threshold = float(load_run(args.model).get("threshold", 0.5))

    paths, labels = list_split(args.split, args.data)
    images = [load_image(path) for path in paths]
    y_true = np.array(labels)
    y_prob = model.predict(tf.stack(images), verbose=0).ravel()

    examples = pick_examples(y_true, y_prob, threshold, args.per_kind)
    figure, axes = plt.subplots(2, len(examples), figsize=(2.6 * len(examples), 5.6), squeeze=False)
    for column, (kind, row) in enumerate(examples):
        image = images[row].numpy()
        axes[0, column].imshow(image.astype(np.uint8))
        axes[0, column].set_title(f"{kind}\np(OSCC) = {y_prob[row]:.2f}", fontsize=9)
        axes[1, column].imshow(overlay(image, grad_cam(model, image)))
        axes[1, column].set_title(pathlib.Path(paths[row]).name, fontsize=7)
    for axis in axes.ravel():
        axis.axis("off")
    figure.suptitle(f"Grad-CAM, {args.split} split. Labels: {CLASSES[0]} / {CLASSES[1]}", fontsize=10)
    figure.tight_layout()
    figure.savefig(out, dpi=160)
    plt.close(figure)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
