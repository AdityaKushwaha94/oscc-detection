import numpy as np
import pytest

import data


def test_load_image_gives_rgb_floats_at_model_size(tiny_data):
    image = data.load_image(str(next((tiny_data / "train" / "oscc").iterdir())))
    assert image.shape == data.IMG_SIZE + (3,)
    assert image.dtype.name == "float32"
    assert 0 <= float(image.numpy().min()) and float(image.numpy().max()) <= 255
    assert float(image.numpy().mean()) > 100   # the bright class, not rescaled to 0..1


def test_list_split_orders_normal_before_oscc(tiny_data):
    paths, labels = data.list_split("val", str(tiny_data))
    assert labels == [0] * 6 + [1] * 6
    assert all(f"/{data.CLASSES[label]}/" in path for path, label in zip(paths, labels, strict=True))
    assert paths[:6] == sorted(paths[:6])


def test_load_split_batches_match_list_split(tiny_data):
    paths, labels = data.list_split("test", str(tiny_data))
    images, batch_labels = next(iter(data.load_split("test", data_dir=str(tiny_data))))
    assert images.shape == (12, *data.IMG_SIZE, 3)
    assert batch_labels.shape == (12, 1)
    assert batch_labels.numpy().ravel().tolist() == labels
    np.testing.assert_allclose(images[0].numpy(), data.load_image(paths[0]).numpy())


def test_shuffle_changes_order_between_epochs_but_keeps_every_image(tiny_data):
    ds = data.load_split("train", shuffle=True, data_dir=str(tiny_data))
    first = next(iter(ds))[1].numpy().ravel().tolist()
    second = next(iter(ds))[1].numpy().ravel().tolist()
    assert sorted(first) == sorted(second) == [0] * 6 + [1] * 6
    assert first != second


def test_missing_split_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="split.py"):
        data.list_split("train", str(tmp_path))
