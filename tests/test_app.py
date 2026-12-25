import numpy as np
import pytest

pytest.importorskip("gradio")

import app  # noqa: E402
from data import IMG_SIZE  # noqa: E402
from train import build_model  # noqa: E402


def test_demo_returns_scores_overlay_and_verdict(tiny_data):
    demo = app.build_app(build_model("vgg16", weights=None), threshold=0.5)
    scores, heat, verdict = demo.fn(str(next((tiny_data / "test" / "oscc").iterdir())))
    assert set(scores) == {"normal", "oscc"} and sum(scores.values()) == pytest.approx(1.0)
    assert heat.shape == IMG_SIZE + (3,) and heat.dtype == np.uint8
    assert "0.50" in verdict
    assert demo.fn(None) == (None, None, "")
