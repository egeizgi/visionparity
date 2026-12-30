import numpy as np

def resize_candidates(original: np.ndarray, width: int, height: int) -> dict:
    try:
        import cv2
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            'detect_resize needs OpenCV and Pillow. '
            'Install them with: pip install "visionparity[resize]"'
        ) from error

    size = (width, height)

    pil_image = Image.fromarray(original)

    return {
        "pillow_bilinear": np.array(pil_image.resize(size, Image.Resampling.BILINEAR)),
        "opencv_nearest": cv2.resize(original, size, interpolation=cv2.INTER_NEAREST),
        "pillow_bicubic": np.array(pil_image.resize(size, Image.Resampling.BICUBIC)),
        "opencv_linear": cv2.resize(original, size, interpolation=cv2.INTER_LINEAR),
        "opencv_area": cv2.resize(original, size, interpolation=cv2.INTER_AREA),
    }

def detect_resize(original: np.ndarray, resized: np.ndarray) -> str:

    if(original.ndim != 3 or resized.ndim != 3):
        raise ValueError("Arrays should have 3 dimensions.")
    if(original.shape[2] != 3 or resized.shape[2] != 3):
        raise ValueError("Arrays should have 3 colour channel.")
    if(original.dtype != np.uint8 or resized.dtype != np.uint8):
        raise ValueError("Dtype should be np.uint8.")

    height, width = resized.shape[:2]
    candidates = resize_candidates(original, width, height)

    diffs = {}

    resized = resized.astype(np.float64)

    for name, img in candidates.items():
        diffs[name] = np.abs(img - resized).mean()


    ranking = sorted(diffs.items(), key=lambda item:item[1])
    best_name, best = ranking[0]
    _, second = ranking[1]

    if best > 0.5:
        return "unknown" # No known method is close enough.
    if best >= 0.5 * second:
        return "unknown" # Best and second are too close to choose.
    else:
        return best_name