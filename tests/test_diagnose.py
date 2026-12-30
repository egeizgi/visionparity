import numpy as np
import pytest

from visionparity import diagnose, format_report
from visionparity.diagnose import describe
from helpers import normalize, make_image, to_unit_range, to_chw, resize_pillow, resize_opencv, swap_channels

def train_fn(img):
    return to_chw(normalize(to_unit_range(resize_pillow(img, 20))))

def serve_fn(img, size=20):
    return to_chw(to_unit_range(swap_channels(resize_opencv(img, size))))

def gray_image():
    return np.full((32, 32, 3), 128, dtype=np.uint8)

def test_unknown_is_not_a_match():
    report = diagnose(train_fn, train_fn, [gray_image()])
    assert report["channels"]["status"] == "unknown"

def test_describe():
    img = make_image(0)
    report = describe(img, serve_fn(img))
    assert report["layout"] == "CHW"
    assert report["channels"] == "BGR"
    assert report["normalization"] == "0-1"
    assert report["resize"] == "opencv_linear"
    assert report["size"] == (20, 20)

def test_finds_all_mismatches():
    report = diagnose(train_fn, serve_fn, [make_image(0)])

    assert report["layout"]["status"] == "match"
    assert report["channels"]["status"] == "mismatch"
    assert report["normalization"]["status"] == "mismatch"
    assert report["resize"]["status"] == "mismatch"

def test_identical_pipelines():
    report = diagnose(train_fn, train_fn, [make_image(0)])
    for row in report.values():
        assert row["status"] == "match"

def test_gray_image_is_ignored():
    report = diagnose(train_fn, serve_fn, [gray_image(), make_image(0)])

    assert report["channels"]["status"] == "mismatch"

def test_size_mismatch():
    report = diagnose(lambda img: serve_fn(img, 20), lambda img: serve_fn(img, 24), [make_image(0)])

    assert report["size"]["status"] == "mismatch"
    assert report["resize"]["status"] == "match"

def test_no_images():

    with pytest.raises(ValueError, match="At least one"):
        report = diagnose(train_fn, serve_fn, [])

def test_format_report():
    report = diagnose(train_fn, serve_fn, [make_image(0)])
    text = format_report(report)

    assert "MISMATCH  channels: RGB -> BGR" in text