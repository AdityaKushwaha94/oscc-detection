"""
Held-out test metrics for the saved checkpoint: the numbers that count.

Reports at the plain 0.5 cut and at the threshold train.py picked on validation,
with bootstrap 95% intervals, split by magnification. Writes metrics.json,
predictions.csv and the figures into results/<name>/.
"""
import argparse
import csv
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from data import CLASSES, DATA_DIR, list_split, load_split
from metrics import binary_metrics, bootstrap_ci, json_safe
from train import predict_split

plt.switch_backend("Agg")   # figures go to files; no display needed


def magnification_of(path: str) -> str:
    name = pathlib.Path(path).name
    return next((tag for tag in ("100x", "400x") if f"_{tag}_" in name), "unknown")


def load_run(model_path: pathlib.Path) -> dict:
    """The sidecar train.py wrote next to the checkpoint; empty if there is none."""
    run_path = model_path.with_suffix(".json")
    return json.loads(run_path.read_text()) if run_path.exists() else {}


def plot_confusion(y_true, y_pred, title: str, path: pathlib.Path) -> None:
    figure, axis = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                           display_labels=CLASSES).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_curves(y_true, y_prob, threshold: float, path: pathlib.Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    fpr, tpr, cuts = roc_curve(y_true, y_prob)
    left.plot(fpr, tpr, label=f"ROC-AUC {roc_auc_score(y_true, y_prob):.3f}")
    left.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    chosen = int(np.argmin(np.abs(cuts - threshold)))
    left.scatter([fpr[chosen]], [tpr[chosen]], color="crimson", zorder=3, label=f"threshold {threshold:.2f}")
    left.set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC")
    left.legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    right.plot(recall, precision)
    right.axhline(float(np.mean(y_true)), linestyle="--", color="grey", linewidth=1, label="OSCC share")
    right.set(xlabel="sensitivity (recall)", ylabel="precision", title="Precision-recall")
    right.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_history(history: dict, head_epochs: int, path: pathlib.Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    epochs = range(1, len(history["loss"]) + 1)
    for axis, key in zip(axes, ("loss", "auc"), strict=True):
        axis.plot(epochs, history[key], label="train")
        axis.plot(epochs, history[f"val_{key}"], label="validation")
        axis.axvline(head_epochs + 0.5, linestyle=":", color="grey")
        axis.set(xlabel="epoch", title=key)
        axis.legend()
    figure.suptitle("dotted line: backbone unfrozen", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out metrics for a saved checkpoint.")
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("models/best.keras"))
    parser.add_argument("--data", default=DATA_DIR, help="folder holding train/ val/ test/")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="output folder; default results/<model file name>")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    out = args.out or pathlib.Path("results") / args.model.stem
    out.mkdir(parents=True, exist_ok=True)
    run = load_run(args.model)
    threshold = float(run.get("threshold", 0.5))

    model = tf.keras.models.load_model(args.model)
    paths, _ = list_split(args.split, args.data)
    y_true, y_prob = predict_split(model, load_split(args.split, data_dir=args.data))
    y_pred = (y_prob >= threshold).astype(int)

    print(f"threshold {threshold:.4f} (picked on validation)")
    print(classification_report(y_true, y_pred, target_names=list(CLASSES)))
    print("confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print(f"ROC-AUC: {roc_auc_score(y_true, y_prob):.4f}")
    print(f"accuracy: {(y_pred == y_true).mean():.4f}")

    magnifications = np.array([magnification_of(path) for path in paths])
    report = {
        "model": str(args.model),
        "backbone": run.get("backbone"),
        "data": args.data,
        "split": args.split,
        "n": int(len(y_true)),
        "n_normal": int((y_true == 0).sum()),
        "n_oscc": int((y_true == 1).sum()),
        "majority_class_accuracy": float(max(np.mean(y_true), 1 - np.mean(y_true))),
        "threshold": threshold,
        "tuned": binary_metrics(y_true, y_prob, threshold),
        "tuned_ci95": bootstrap_ci(y_true, y_prob, threshold, n_boot=args.bootstrap),
        "at_0.5": binary_metrics(y_true, y_prob, 0.5),
        "by_magnification": {
            tag: {"n": int((magnifications == tag).sum()),
                  **binary_metrics(y_true[magnifications == tag], y_prob[magnifications == tag], threshold)}
            for tag in sorted(set(magnifications))
        },
    }
    (out / "metrics.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")

    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["filename", "label", "p_oscc", "predicted"])
        for path, label, prob, pred in zip(paths, y_true, y_prob, y_pred, strict=True):
            writer.writerow([pathlib.Path(path).name, CLASSES[label], f"{prob:.6f}", CLASSES[pred]])

    plot_confusion(y_true, y_pred, f"{args.split}, threshold {threshold:.2f}", out / "confusion_matrix.png")
    plot_curves(y_true, y_prob, threshold, out / "curves.png")
    if "history" in run:
        plot_history(run["history"], run.get("head_epochs_run", 0), out / "history.png")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
