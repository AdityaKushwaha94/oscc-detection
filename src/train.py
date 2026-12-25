"""
Two-phase transfer learning for OSCC vs normal histopathology. VGG16 by default.

Phase 1 trains a small head on frozen ImageNet features. Phase 2 unfreezes the
last convolutional block and fine-tunes at a low learning rate. Class weights
correct for the dataset's imbalance. The best checkpoint across both phases, by
validation ROC-AUC, lands in models/best.keras. A decision threshold is then
picked on validation and written next to it as models/best.json.
"""
import argparse
import collections
import json
import pathlib

import numpy as np
import tensorflow as tf

from backbones import BACKBONES, unfreeze
from data import DATA_DIR, IMG_SIZE, SEED, augmentation, load_split
from metrics import binary_metrics, json_safe, pick_threshold

HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
MIN_SENSITIVITY = 0.95   # the threshold must still catch this share of OSCC on validation
MONITOR = "val_auc"


def build_model(backbone: str = "vgg16", weights: str | None = "imagenet") -> tf.keras.Model:
    spec = BACKBONES[backbone]
    base = spec.build(include_top=False, weights=weights, input_shape=IMG_SIZE + (3,))
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation()(inputs)
    x = spec.preprocess(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)


def class_weights(ds: tf.data.Dataset) -> dict:
    """Weight each class inversely to its frequency in the training split."""
    counts = collections.Counter()
    for _, labels in ds:
        values, freq = np.unique(labels.numpy().astype(int), return_counts=True)
        counts.update(dict(zip(values.tolist(), freq.tolist(), strict=True)))
    total = sum(counts.values())
    return {cls: total / (len(counts) * n) for cls, n in counts.items()}


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])


def callbacks(model_path: pathlib.Path, best_so_far: float | None = None) -> list:
    """Checkpoint and early stopping watch the same number, so they cannot disagree."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path), monitor=MONITOR, mode="max", save_best_only=True,
            initial_value_threshold=best_so_far),
        tf.keras.callbacks.EarlyStopping(
            monitor=MONITOR, mode="max", patience=4, restore_best_weights=True),
    ]


def predict_split(model: tf.keras.Model, ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """True labels and predicted OSCC probabilities, in dataset order."""
    y_true = np.concatenate([labels.numpy().ravel() for _, labels in ds]).astype(int)
    y_prob = model.predict(ds, verbose=0).ravel().astype(float)
    return y_true, y_prob


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-phase transfer learning, OSCC vs normal.")
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="vgg16")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet",
                        help="'none' starts from random weights; only useful for smoke tests")
    parser.add_argument("--data", default=DATA_DIR, help="folder holding train/ val/ test/")
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("models/best.keras"))
    parser.add_argument("--head-epochs", type=int, default=HEAD_EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS)
    parser.add_argument("--min-sensitivity", type=float, default=MIN_SENSITIVITY)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train_ds = load_split("train", shuffle=True, data_dir=args.data, seed=args.seed)
    val_ds = load_split("val", data_dir=args.data)
    weights = class_weights(train_ds)
    print("class weights:", weights)

    model = build_model(args.backbone, None if args.weights == "none" else args.weights)
    args.model.parent.mkdir(parents=True, exist_ok=True)

    # Phase 1: head only.
    compile_model(model, 1e-3)
    head = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs,
                     class_weight=weights, callbacks=callbacks(args.model))

    # Phase 2: unfreeze the last conv block and fine-tune gently. The checkpoint
    # is only overwritten if fine-tuning beats the best head-only epoch.
    unfreeze(model)
    compile_model(model, 1e-5)
    fine = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                     class_weight=weights,
                     callbacks=callbacks(args.model, best_so_far=max(head.history[MONITOR])))

    best = tf.keras.models.load_model(args.model)
    y_true, y_prob = predict_split(best, val_ds)
    threshold = pick_threshold(y_true, y_prob, args.min_sensitivity)

    history = {key: head.history[key] + fine.history[key] for key in head.history}
    run = {
        "backbone": args.backbone,
        "weights": args.weights,
        "data": args.data,
        "seed": args.seed,
        "threshold": threshold,
        "min_sensitivity": args.min_sensitivity,
        "class_weights": {str(cls): weight for cls, weight in weights.items()},
        "head_epochs_run": len(head.history["loss"]),
        "fine_tune_epochs_run": len(fine.history["loss"]),
        "validation": binary_metrics(y_true, y_prob, threshold),
        "history": history,
        "tensorflow": tf.__version__,
        "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    run_path = args.model.with_suffix(".json")
    run_path.write_text(json.dumps(json_safe(run), indent=2) + "\n")

    print(f"best checkpoint: {args.model}")
    print(f"threshold {threshold:.4f} (validation sensitivity >= {args.min_sensitivity}), saved to {run_path}")


if __name__ == "__main__":
    main()
