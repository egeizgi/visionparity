# visionparity
 
[![tests](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml/badge.svg)](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/visionparity)](https://pypi.org/project/visionparity/)
[![License](https://img.shields.io/github/license/egeizgi/visionparity)](https://github.com/egeizgi/visionparity/blob/main/LICENSE)
 
**Your model works in training but gets worse in production? Check the preprocessing first.**
 
visionparity compares your training and serving preprocessing on the same images and tells you what differs:
 
![Training and production images side by side, with the visionparity report](https://raw.githubusercontent.com/egeizgi/visionparity/main/docs/demo.png)

> **Alpha:** the API may still change.

## Why it matters

![The same photo as the model sees it under six preprocessing setups](https://raw.githubusercontent.com/egeizgi/visionparity/main/docs/mismatches.png)

*The same photo as the model sees it. Percentages are ResNet-50 accuracy on 10,000 images, not on this photo. Photo: Chelsea by Stefan van der Walt, CC0.*

These mismatches raise no error. The model still runs, it just gets worse. Top-1 accuracy of a pretrained ResNet-50 on 10,000 images:

| Serving preprocessing | Accuracy | Change (points) |
|---|---|---|
| Same as training | 61.1% | |
| OpenCV linear resize instead of Pillow | 59.6% | -1.5 |
| OpenCV nearest resize instead of Pillow | 55.7% | -5.4 |
| BGR instead of RGB | 47.2% | -13.9 |
| Missing mean/std | 40.9% | -20.2 |
| BGR and missing mean/std | 30.5% | -30.6 |
| Raw 0-255 input | 0.1% | -61.0 |

On 200 of these images, `diagnose()` was asked about the channels, normalization, and resize method of each mismatch, one image at a time. Of 3,600 answers, 3,552 (98.7%) were correct, 48 were `unknown`, and none were wrong.

<details>
<summary>How this was measured</summary>

- Model: torchvision ResNet-50 with `IMAGENET1K_V1` weights
- Data: [ImageNetV2](https://github.com/modestyachts/ImageNetV2) matched-frequency, 10,000 images, MIT license
- Images are resized directly to 224x224 without a center crop, so the baseline is not comparable to published ResNet-50 results
- Download the data into `benchmarks/data/`, then run `uv run benchmarks/benchmark.py`

</details>
 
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
 
- Support for center crop and padding
 
## License
 
MIT
 