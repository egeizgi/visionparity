import numpy as np
import pytest

from visionparity import detect_channel_swap

def make_image(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)

def test_same_image():
    img = make_image(0)
    assert detect_channel_swap(img, img) == "same"

def test_swapped_image():
    img = make_image(0)
    swapped_img = img[..., ::-1]
    assert detect_channel_swap(img, swapped_img) == "swapped"

def test_gray_image():
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    assert detect_channel_swap(img, img) == "unknown"

def test_unrelated_images():
    img1 = make_image(0)
    img2 = make_image(1)
    assert detect_channel_swap(img1, img2) == "unknown"

def test_different_shaped_images():
    img1 = np.zeros((32, 32, 3), dtype=np.uint8)
    img2 = np.zeros((28, 28, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="same shape"):
        detect_channel_swap(img1, img2)

def test_missing_channels_axis():
    img1 = np.zeros((32, 32), dtype=np.uint8)
    img2 = np.zeros((32, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="Arrays should be 3 dimension"):
        detect_channel_swap(img1, img2)

def test_wrong_channel_count():
    img1 = np.zeros((32, 32, 4), dtype=np.uint8)
    img2 = np.zeros((32, 32, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="Arrays should have 3 color channel."):
        detect_channel_swap(img1, img2)