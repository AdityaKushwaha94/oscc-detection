import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def tiny_data(tmp_path):
    """A fake dataset in the real layout: dark 'normal' images, bright 'oscc' images."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    for split in ("train", "val", "test"):
        for name, level in (("normal", 60), ("oscc", 190)):
            folder = root / split / name
            folder.mkdir(parents=True)
            for index in range(6):
                pixels = np.clip(rng.normal(level, 25, (48, 64, 3)), 0, 255).astype(np.uint8)
                tag = "100x" if index % 2 else "400x"
                Image.fromarray(pixels).save(folder / f"{name}_{tag}_{index}.jpg")
    return root
