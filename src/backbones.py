"""Backbone registry: everything that differs between architectures, in one place."""
import dataclasses
from collections.abc import Callable

import tensorflow as tf


@dataclasses.dataclass(frozen=True)
class Backbone:
    build: Callable                       # keras.applications constructor
    preprocess: Callable                  # the matching preprocess_input
    fine_tune_prefixes: tuple[str, ...]   # layers opened in phase 2
    cam_layer: str                        # last spatial feature map, used by Grad-CAM


BACKBONES = {
    "vgg16": Backbone(
        tf.keras.applications.VGG16,
        tf.keras.applications.vgg16.preprocess_input,
        ("block5",),
        "block5_conv3",
    ),
    "resnet50": Backbone(
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
        ("conv5",),
        "conv5_block3_out",
    ),
    "efficientnetb0": Backbone(
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
        ("block7", "top"),
        "top_activation",
    ),
}


def get_backbone(model: tf.keras.Model) -> tf.keras.Model:
    """The pretrained sub-model inside a classifier built by train.build_model."""
    for layer in model.layers:
        if layer.name in BACKBONES:
            return layer
    raise ValueError(f"no known backbone in model; expected one of {sorted(BACKBONES)}")


def unfreeze(model: tf.keras.Model) -> None:
    """Phase 2: open the last block of the backbone. BatchNorm layers stay frozen."""
    base = get_backbone(model)
    prefixes = BACKBONES[base.name].fine_tune_prefixes
    base.trainable = True
    for layer in base.layers:
        layer.trainable = (layer.name.startswith(prefixes)
                           and not isinstance(layer, tf.keras.layers.BatchNormalization))
