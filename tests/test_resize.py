import numpy as np
import pytest

from visionparity import detect_resize
from visionparity.resize import resize_candidates
from helpers import make_image, resize_opencv, resize_pillow, to_unit_range

def test_pillow_bilinear():
    img = make_image(0)
    resized = resize_pillow(img, 20)

    assert detect_resize(img, resized) == "pillow_bilinear"

def test_opencv_linear():
    img = make_image(0)
    resized = resize_opencv(img, 20)

    assert detect_resize(img, resized) == "opencv_linear"

def test_exact_half_is_ambiguous():
    img = make_image(0)
    resized = resize_opencv(img, 16) # Half of the original

    assert detect_resize(img, resized) == "unknown"

def test_unrelated_image():
    img = make_image(0)
    resized = make_image(1)[:20, :20]

    assert detect_resize(img, resized) == "unknown"

def test_float_input():
    img = make_image(0)
    resized = to_unit_range(resize_pillow(img, 20))

    with pytest.raises(ValueError, match="uint8"):
        detect_resize(img, resized)

def test_small_change():
    img = make_image(0)
    resized = resize_pillow(img, 20)
    resized[::10] += 1 # Increase every 10th row 1

    assert detect_resize(img, resized) == "pillow_bilinear"

def test_all_known_methods():
    img = make_image(0)

    for name, resized in resize_candidates(img, 20, 20).items():
        assert detect_resize(img, resized) == name