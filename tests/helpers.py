import numpy as np
from PIL import Image
import cv2

def make_image(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)

def swap_channels(img):
    return img[..., ::-1]

def to_chw(img):
    return np.transpose(img, (2, 0, 1))

def to_unit_range(img):
    img = img.astype(np.float64)
    return img/255

def normalize(img):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float64)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float64)

    return (img - mean) / std

def resize_pillow(img, size):
    return np.array(Image.fromarray(img).resize((size, size), Image.Resampling.BILINEAR))

def resize_opencv(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
