import numpy as np
import pytest
import tensorflow as tf

from backbones import BACKBONES, get_backbone, unfreeze
from data import IMG_SIZE
from gradcam import grad_cam, overlay, pick_examples
from train import build_model


@pytest.fixture(scope="module", params=sorted(BACKBONES))
def model(request):
    tf.keras.utils.set_random_seed(0)
    return build_model(request.param, weights=None)


def _image(seed=0):
    return np.random.default_rng(seed).uniform(0, 255, IMG_SIZE + (3,)).astype(np.float32)


def test_head_only_model_trains_two_weights_and_outputs_a_probability(model):
    assert get_backbone(model).name in BACKBONES
    assert len(model.trainable_weights) == 2   # Dense kernel and bias
    output = model(_image()[np.newaxis], training=False).numpy()
    assert output.shape == (1, 1) and 0.0 <= float(output[0, 0]) <= 1.0


def test_inference_ignores_augmentation(model):
    image = _image()[np.newaxis]
    np.testing.assert_allclose(model(image, training=False).numpy(), model(image, training=False).numpy())


def test_unfreeze_opens_only_the_last_block_and_never_batchnorm(model):
    unfreeze(model)
    base = get_backbone(model)
    prefixes = BACKBONES[base.name].fine_tune_prefixes
    opened = [layer for layer in base.layers if layer.trainable and layer.weights]
    assert opened
    assert all(layer.name.startswith(prefixes) for layer in opened)
    assert not any(isinstance(layer, tf.keras.layers.BatchNormalization) for layer in opened)
    frozen_early = [layer for layer in base.layers if layer.weights and not layer.name.startswith(prefixes)]
    assert frozen_early and not any(layer.trainable for layer in frozen_early)


def test_grad_cam_is_a_normalised_map_at_image_size(model):
    cam = grad_cam(model, _image())
    assert cam.shape == IMG_SIZE
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    blended = overlay(_image(), cam)
    assert blended.shape == IMG_SIZE + (3,) and blended.dtype == np.uint8


def test_model_survives_save_and_load(model, tmp_path):
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path)
    image = _image(3)[np.newaxis]
    np.testing.assert_allclose(restored(image, training=False).numpy(),
                               model(image, training=False).numpy(), rtol=1e-5, atol=1e-6)
    assert get_backbone(restored).name == get_backbone(model).name
    assert grad_cam(restored, image[0]).shape == IMG_SIZE


def test_pick_examples_takes_confident_hits_and_worst_misses():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.6, 0.1, 0.2, 0.4, 0.8])
    assert pick_examples(y_true, y_prob, threshold=0.5, per_kind=1) == [
        ("true OSCC", 0), ("true normal", 3), ("missed OSCC", 2), ("false alarm", 5)]
