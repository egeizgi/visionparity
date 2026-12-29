from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from helpers import make_image, swap_channels, to_chw, to_unit_range, normalize, resize_opencv, resize_pillow
from visionparity import detect_channel_swap

photo = Path(__file__).parent / "data" / "image.png"

@pytest.mark.skipif(not photo.exists(), reason="local photo not available")
def test_real_photo():
    img = np.array(Image.open(photo).convert("RGB"))
    assert detect_channel_swap(img, swap_channels(img)) == "swapped"

def test_to_chw_shape():
    img = make_image(0)
    assert to_chw(img).shape == (3, 32, 32)

def test_to_unit_range():
    img = make_image(0)
    assert to_unit_range(img).min() >= 0 and to_unit_range(img).max() <= 1

def test_resize_methods_differ():
    img = make_image(0)
    assert not np.equal(resize_pillow(img, 16), resize_opencv(img, 16)).all()

def test_helpers_can_be_combined():
    img = make_image(0)
    assert to_chw(normalize(to_unit_range(swap_channels(resize_opencv(img, 16))))).shape == (3, 16, 16)

def test_swap_channels_twice():
    img = make_image(0)
    assert np.array_equal(swap_channels(swap_channels(img)), img)