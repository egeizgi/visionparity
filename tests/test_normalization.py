import numpy as np
import pytest

from visionparity.normalization import fit_line
from helpers import make_image, normalize, to_unit_range

def test_same_image():
    img = make_image(0)

    x = img[..., 0] # assume red channel
    y = img[..., 0]

    scale, offset, error = fit_line(x, y)

    assert scale == pytest.approx(1)
    assert offset == pytest.approx(0, abs=1e-6)
    assert error == pytest.approx(0, abs=1e-6)

def test_constant_channel():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img = normalize(to_unit_range(img))

    assert fit_line(img[..., 0], img[..., 0]) is None

def test_unit_range():
    img = make_image(0)

    x = img[..., 0]
    y = to_unit_range(img)[..., 0]

    scale, offset, error = fit_line(x, y)

    assert scale == pytest.approx(1/255)
    assert offset == pytest.approx(0, abs=1e-6)
    assert error == pytest.approx(0, abs=1e-6)

def test_imagenet():
    img = make_image(0)

    x = to_unit_range(img)[..., 0]
    y = normalize(to_unit_range(img))[..., 0]

    scale, offset, error = fit_line(x, y)

    assert scale == pytest.approx(1 / 0.229)
    assert offset == pytest.approx(-0.485 / 0.229)
    assert error == pytest.approx(0, abs=1e-6)

def test_unrelated_images():
    x = make_image(0)[..., 0]
    y = make_image(1)[..., 0]

    _, _, error = fit_line(x, y)

    assert error >= 0.5