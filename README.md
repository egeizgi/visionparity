# visionparity
 
[![tests](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml/badge.svg)](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/visionparity)](https://pypi.org/project/visionparity/)
[![License](https://img.shields.io/github/license/egeizgi/visionparity)](https://github.com/egeizgi/visionparity/blob/main/LICENSE)
 
**Your model works in training but gets worse in production? Check the preprocessing first.**
 
visionparity compares your training and serving preprocessing on the same images and tells you what differs:
 
```text
OK        layout: CHW -> CHW
MISMATCH  channels: RGB -> BGR
OK        normalization: imagenet -> imagenet
MISMATCH  resize: pillow_bilinear -> opencv_linear
OK        size: (224, 224) -> (224, 224)
```
 
> **Alpha:** the API may still change.
 
## Installation
 
```bash
pip install "visionparity[resize]"
```
 
If you already have `opencv-python` installed, use `pip install visionparity pillow` instead. Two OpenCV packages in one environment can break each other.
 
## Usage
 
Pass your two preprocessing functions and a few sample images:
 
```python
import cv2
import numpy as np
from PIL import Image
from visionparity import diagnose, format_report
 
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
 
 
def train_fn(img):
    img = np.array(Image.fromarray(img).resize((224, 224), Image.Resampling.BILINEAR))
    return ((img / 255 - MEAN) / STD).transpose(2, 0, 1)
 
 
def serve_fn(img):
    img = cv2.resize(img, (224, 224))
    img = img[..., ::-1]  # the bug: RGB becomes BGR
    return ((img / 255 - MEAN) / STD).transpose(2, 0, 1)
 
 
# Use your own photos here: uint8 RGB arrays with shape (H, W, 3)
rng = np.random.default_rng(0)
images = [rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8) for _ in range(3)]
 
report = diagnose(train_fn, serve_fn, images)
print(format_report(report))
```
 
`report` is a plain dictionary, so you can also use it in tests:
 
```python
assert report["channels"]["status"] == "match"
```
 
### Command line

If your serving code is not in Python, save both outputs as `.npy` files and compare them from the terminal:

```bash
visionparity compare train.npy serve.npy --original image.png
```

`--original` is the image that both pipelines started from, before any preprocessing.

| Exit code | Meaning |
|---|---|
| `0` | No mismatch found |
| `1` | At least one mismatch |
| `2` | A file could not be read or compared |

A mismatch gives a non-zero exit code, so the command can also stop a CI job.

## What it checks
 
| Check | Recognized values |
|---|---|
| `layout` | `HWC`, `CHW` |
| `channels` | `RGB`, `BGR` |
| `normalization` | `0-255`, `0-1`, `imagenet`, `custom` |
| `resize` | `none`, Pillow bilinear and bicubic, OpenCV nearest, linear, and area |
| `size` | height and width of the output |
 
When there is not enough evidence, the status is `unknown` instead of a guess.
 
You can also call the single checks directly: `detect_channel_swap`, `detect_layout`, `detect_normalization`, and `detect_resize`.
 
## Limitations
 
- Cropping, padding, and rotation are not supported yet and are reported as `unknown`.
- Each function must return a single 3-channel image without a batch dimension.
- Color images work best. Grayscale images cannot reveal the channel order.
 
## Planned
 
- Benchmark of the accuracy loss caused by each mismatch
 
## License
 
MIT
 