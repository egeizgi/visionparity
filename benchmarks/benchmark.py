# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "visionparity[resize]"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# torchvision = { index = "pytorch-cu128" }
# visionparity = { path = "..", editable = true }
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///

import random
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

from visionparity import diagnose

DATA = Path(__file__).parent / "data" / "imagenetv2-matched-frequency-format-val"
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
BATCH_SIZE = 32

VARIANTS = {
    "baseline": {},
    "OpenCV linear resize": {"resize": "opencv_linear"},
    "OpenCV nearest resize": {"resize": "opencv_nearest"},
    "BGR instead of RGB": {"channels": "BGR"},
    "Missing mean/std": {"normalization": "0-1"},
    "Raw 0-255 input": {"normalization": "0-255"},
    "BGR + missing mean/std": {"channels": "BGR", "normalization": "0-1"},
}

DEFAULTS = {"resize": "pillow_bilinear", "channels": "RGB", "normalization": "imagenet"}
     
def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = load_samples(count)
    print("device:", device, "| images:", len(samples))

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(device).eval()
    base = None

    for name, settings in VARIANTS.items():
        accuracy = evaluate(model, device, samples, lambda img: preprocess(img, **settings))
        if base is None:
            base = accuracy
        print(f"{name:<25} {accuracy:>6.1%} {(accuracy - base) * 100:>+6.1f}")

    print("diagnose:", check_diagnose(samples[:200]))

def load_samples(count):
    samples = []
    for file in sorted(DATA.glob("*/*.jpeg")):
        samples.append((file, int(file.parent.name)))
    random.Random(0).shuffle(samples)
    return samples[:count]

def preprocess(img, resize="pillow_bilinear", channels="RGB", normalization="imagenet"):
    if resize == "pillow_bilinear":
        img = np.array(Image.fromarray(img).resize((224, 224), Image.Resampling.BILINEAR))
    elif resize == "opencv_linear":
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    elif resize == "opencv_nearest":
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_NEAREST)
    else:
        raise ValueError("Resize method should be the one of [\"pillow_bilinear\", \"opencv_linear\", \"opencv_nearest\"]")

    if channels == "BGR":
        img = img[:, :, ::-1]

    if normalization == "imagenet":
        img = ((img / 255) - MEAN) / STD
    elif normalization == "0-1":
        img = img / 255
    elif normalization != "0-255":
        raise ValueError(f"Unknown normalization: {normalization}")

    return img.transpose(2, 0, 1)

def evaluate(model, device, samples, preprocess):
    correct = 0
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        inputs = []
        labels = []
        for file, label in batch:
            img = np.array(Image.open(file).convert("RGB"))
            inputs.append(preprocess(img))
            labels.append(label)

        x = torch.tensor(np.stack(inputs), dtype=torch.float32, device=device)
        with torch.inference_mode():
            predictions = model(x).argmax(dim=1).cpu().numpy()
        correct += int((predictions == np.array(labels)).sum())

    return correct / len(samples)

def check_diagnose(samples):
    counts = {"correct": 0, "unknown": 0, "wrong": 0}

    for name, settings in VARIANTS.items():
        if name == "baseline":
            continue

        for file, _ in samples:
            img = np.array(Image.open(file).convert("RGB"))
            report = diagnose(preprocess, lambda x: preprocess(x, **settings), [img])

            for key, default in DEFAULTS.items():
                answer = report[key]["serve"]
                expected = settings.get(key, default)

                if answer == expected:
                    counts["correct"] += 1
                elif answer == "unknown":
                    counts["unknown"] += 1
                else:
                    counts["wrong"] += 1
                    print("WRONG", file.name, name, key, answer)
    return counts
                


if __name__ == "__main__":
    main()