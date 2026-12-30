import numpy as np

ImageNet_MEAN = np.array([0.485, 0.456, 0.406])
ImageNet_STD = np.array([0.229, 0.224, 0.225])


KNOWN = [
    ("same", np.ones(3), np.zeros(3)),
    ("range", np.full(3, 1/255), np.zeros(3)),
    ("imagenet", 1 / ImageNet_STD, -ImageNet_MEAN/ImageNet_STD),
    ("imagenet", 1 / (255 * ImageNet_STD), -ImageNet_MEAN/ImageNet_STD),
]

def fit_line(x: np.ndarray, y: np.ndarray):
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    if(x.min() == x.max() or y.min() == y.max()):
        return None
    scale, offset = np.polyfit(x, y, 1)
    x_predict = x * scale + offset
    error = np.abs(y - x_predict).mean() / y.std()

    return scale, offset, error

def fit_channels(arr1: np.ndarray, arr2: np.ndarray):
    scales = []
    offsets = []
    errors = []

    for c in range(3):
        result = fit_line(arr1[..., c], arr2[..., c])
    
        if result == None:
            return None

        scale, offset, error = result

        if error >= 0.05:
            return None

        scales.append(scale)
        offsets.append(offset)
        errors.append(error)

    return scales, offsets, max(errors)

def detect_normalization(arr1: np.ndarray, arr2: np.ndarray) -> str:

    if (arr1.ndim != 3 or arr2.ndim != 3):
        raise ValueError("Arrays should have 3 dimensions.")
    if (arr1.shape[2] != 3 or arr2.shape[2] != 3):
        raise ValueError("Arrays should have 3 colour channel.")
    if (arr1.shape != arr2.shape):
        raise ValueError("Arrays must have the same shape.")

    for a, b in [(arr1, arr2), (arr2, arr1)]:
        result = fit_channels(a, b)

        if result == None:
            return "unknown"

        scales, offsets, _ = result

        for name, known_scales, known_offsets in KNOWN:
            if(np.allclose(scales, known_scales, rtol=0.01, atol=0) and np.allclose(offsets, known_offsets, rtol=0, atol=0.01)):
                return name

    return "different"