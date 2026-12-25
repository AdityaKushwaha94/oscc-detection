"""Local demo: drop in a slide image, get the OSCC probability and a Grad-CAM overlay."""
import argparse
import pathlib

import gradio as gr
import tensorflow as tf

from data import CLASSES, load_image
from evaluate import load_run
from gradcam import grad_cam, overlay
from predict import classify

NOTICE = ("Research demo of a VGG16 transfer-learning classifier for H&E oral biopsy images. "
          "**Not a medical device. Not a diagnosis.** Trained on one public dataset from one centre.")


def build_app(model: tf.keras.Model, threshold: float) -> gr.Interface:
    def analyse(path: str | None):
        if path is None:
            return None, None, ""
        image = load_image(path)
        probability, label = classify(model, image, threshold)
        scores = {CLASSES[1]: probability, CLASSES[0]: 1 - probability}
        verdict = f"Call at threshold {threshold:.2f}: **{label}**"
        return scores, overlay(image.numpy(), grad_cam(model, image)), verdict

    return gr.Interface(
        fn=analyse,
        inputs=gr.Image(type="filepath", label="H&E slide image"),
        outputs=[gr.Label(label="Model output"),
                 gr.Image(label="Grad-CAM: regions pushing towards OSCC"),
                 gr.Markdown()],
        title="OSCC detection demo",
        description=NOTICE,
        flagging_mode="never",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Gradio demo.")
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("models/best.keras"))
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    threshold = float(load_run(args.model).get("threshold", 0.5))
    build_app(model, threshold).launch()


if __name__ == "__main__":
    main()
