import numpy as np
import pytest

from visionparity.normalization import fit_line, detect_normalization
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

def test_detect_same():
    img = make_image(0)

    assert detect_normalization(img, img) == "same"

def test_detect_range():
    img = make_image(0)
    unit = to_unit_range(img)

    assert detect_normalization(img, unit) == "range"

def test_detect_imagenet_from_unit():
    img = make_image(0)
    unit = to_unit_range(img)

    assert detect_normalization(unit, normalize(unit)) == "imagenet"

def test_detect_imagenet_from_255():
    img = make_image(0)
    unit = to_unit_range(img)

    assert detect_normalization(img, normalize(unit)) == "imagenet"

def test_detect_reversed_order():
    img = make_image(0)
    unit = to_unit_range(img)

    assert detect_normalization(normalize(unit), img) == "imagenet"

def test_detect_different():
    img = make_image(0)
    unit = to_unit_range(img)

    assert detect_normalization(unit, (unit - 0.5) / 0.5) == "different"

def test_detect_unrelated():
    img1 = make_image(0)
    img2 = make_image(1)

    assert detect_normalization(img1, img2) == "unknown"

def test_detect_constant():
    img = np.zeros((32, 32, 3))

    assert detect_normalization(img, img) == "unknown"

def test_detect_wrong_shape():
    img1 = np.ones((32, 32, 3))
    img2 = np.ones((28, 28, 3))

    with pytest.raises(ValueError, match="Arrays must have the same shape."):
        detect_normalization(img1, img2)
