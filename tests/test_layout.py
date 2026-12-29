import numpy as np
import pytest

from visionparity import detect_layout
from helpers import make_image, to_chw

def test_detects_hwc():
    img = make_image(0)
    assert detect_layout(img) == "HWC"

def test_detects_chw():
    img = make_image(0)
    assert detect_layout(to_chw(img)) == "CHW"

def test_ambiguous_shape():
    img = np.zeros((3, 224, 3))
    assert detect_layout(img) == "unknown"

def test_wrong_channel_count():
    img = np.zeros((224, 224, 4))
    assert detect_layout(img) == "unknown"

def test_miss_dimension():
    img = np.zeros((32, 32))
    with pytest.raises(ValueError, match = "Array should have 3 dimensions."):
        detect_layout(img)