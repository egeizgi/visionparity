# visionparity
[![tests](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml/badge.svg)](https://github.com/egeizgi/visionparity/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/visionparity)](https://pypi.org/project/visionparity/)
[![License](https://img.shields.io/github/license/egeizgi/visionparity)](LICENSE)

Detect preprocessing mismatches between training and deployment in computer vision models.

> **Early alpha:** currently detects RGB/BGR channel swaps only.

## Installation

```bash
pip install visionparity
```

## Usage

```python
import numpy as np
from visionparity import detect_channel_swap

rng = np.random.default_rng(0)
train_image = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
served_image = train_image[..., ::-1]  # RGB -> BGR

print(detect_channel_swap(train_image, served_image))  # swapped
```

Both images must be NumPy arrays with the same `(H, W, 3)` shape.

| Result | Meaning |
|---|---|
| `same` | The channel order matches |
| `swapped` | The channels are reversed (RGB/BGR) |
| `unknown` | Not enough evidence to decide, e.g. grayscale or unrelated images |

## License

MIT
