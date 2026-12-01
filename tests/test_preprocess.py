"""Preprocessing must be deterministic and stable (it is mirrored in the app)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from data.preprocess import DEFAULT_CONFIG, EmptySignatureError, preprocess, read_image
from tests.synthetic import draw_signature, person_base

FIXTURES = Path(__file__).parent / "fixtures"


def _sample(seed=0):
    rng = np.random.default_rng(seed)
    return draw_signature(person_base(rng), rng, 0.01)


def test_output_shape_range_and_dtype():
    out = preprocess(_sample()).image
    assert out.shape == (DEFAULT_CONFIG.out_h, DEFAULT_CONFIG.out_w)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert out.max() > 0.5  # ink is bright


def test_deterministic_byte_identical():
    img = _sample()
    a = preprocess(img).image
    b = preprocess(img.copy()).image
    assert a.tobytes() == b.tobytes()


def test_colour_and_gray_inputs_agree():
    gray = _sample()
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(preprocess(gray).image, preprocess(bgr).image)


def test_blank_image_raises():
    with pytest.raises(EmptySignatureError):
        preprocess(np.full((300, 700), 240, np.uint8))


def test_shadow_does_not_change_much():
    """Uneven lighting should be removed by the lighting-flattening step."""
    img = _sample().astype(np.float32)
    ramp = np.linspace(1.0, 0.45, img.shape[1])[None, :]
    shadowed = np.clip(img * ramp, 0, 255).astype(np.uint8)
    a, b = preprocess(img.astype(np.uint8)).image, preprocess(shadowed).image
    assert np.abs(a - b).mean() < 0.03


def test_signature_is_centred_and_fills_one_side():
    out = preprocess(_sample()).image
    ys, xs = np.nonzero(out > 0.1)
    h, w = out.shape
    # aspect-preserving fit: the ink touches (nearly) both ends of at least one axis
    assert (xs.max() - xs.min() > 0.9 * w) or (ys.max() - ys.min() > 0.9 * h)
    assert abs((xs.min() + xs.max()) / 2 - w / 2) < 0.1 * w


def test_quality_signals_present():
    q = preprocess(_sample()).quality
    assert set(q) == {"blur", "brightness", "ink_ratio"}
    assert q["ink_ratio"] > 0


@pytest.mark.parametrize("name", sorted(p.stem for p in FIXTURES.glob("*.png")))
def test_golden_outputs(name):
    """Any change to preprocessing output must be deliberate: regenerate with
    `python -m tests.make_golden` and explain why in the commit."""
    out = preprocess(read_image(str(FIXTURES / f"{name}.png"))).image
    expected = np.load(FIXTURES / f"{name}.npy")
    assert np.array_equal(np.round(out * 255).astype(np.uint8), expected)
