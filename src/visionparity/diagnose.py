import numpy as np

from .normalization import fit_channels, ImageNet_STD, ImageNet_MEAN
from .resize import resize_candidates
from .layout import detect_layout

NORMALIZATIONS = [
    ("0-255", np.ones(3), np.zeros(3)),
    ("0-1", np.full(3, 1 / 255), np.zeros(3)),
    ("imagenet", 1 / (255 * ImageNet_STD), -ImageNet_MEAN / ImageNet_STD),
]

def find_matches(original: np.ndarray, output: np.ndarray) -> list:
    if (output.shape == original.shape):
        candidates = {"none": original}       # If there is no resizing

    else:
        height, width = output.shape[:2]
        candidates = resize_candidates(original, width, height)
    matches = []

    for resize, img in candidates.items():
        for channels, source in [("RGB", img), ("BGR", img[...,::-1])]:
            result = fit_channels(source, output)

            if result is None:
                continue

            scales, offsets, error = result

            matches.append({
                "resize": resize,
                "channels": channels,
                "scales": scales,
                "offsets": offsets,
                "error": error,
            })
    return sorted(matches, key=lambda m: m['error'])

def name_normalization(scales, offsets) -> str:
    for name, known_scales, known_offsets in NORMALIZATIONS:
        if(np.allclose(scales, known_scales, rtol=0.02, atol=0) and np.allclose(offsets, known_offsets, rtol=0, atol=0.02)):
            return name
    return "custom"

def describe(original: np.ndarray, output: np.ndarray) -> dict:
    result = {
        "layout": detect_layout(output),
        "channels": "unknown",
        "normalization": "unknown",
        "resize": "unknown",
        "size": "unknown",
    }

    if(result["layout"] == "unknown"):
        return result
    elif(result["layout"] == "CHW"):
        output = np.transpose(output, (1, 2, 0))
    result["size"] = output.shape[:2]

    matches = find_matches(original, output)
    if not matches:
        return result

    best = matches[0]
    limit = max(2 * best["error"], 1e-6)
    close = [m for m in matches if m["error"] <= limit]

    if len({m["channels"] for m in close}) == 1:
        result["channels"] = best["channels"]
        result["normalization"] = name_normalization(best["scales"], best["offsets"])

    if len({m["resize"] for m in close}) == 1:
        result["resize"] = best["resize"]

    return result

def combine(descriptions: list) -> dict:
    combined = {}
    for key in descriptions[0]:
        values = {d[key] for d in descriptions if d[key] != "unknown"}
        combined[key] = values.pop() if len(values) == 1 else "unknown"
    return combined

def compare(train:dict, serve:dict) -> dict:
    report = {}

    for key in train:
        if train[key] == "unknown" or serve[key] == "unknown":
            status = "unknown"
        elif train[key] == serve[key]:
            status = "match"
        else:
            status = "mismatch"

        report[key] = {
            "train": train[key],
            "serve": serve[key],
            "status": status,
        } 
    return report

def diagnose(train_fn, serve_fn, images) -> dict:
    if len(images) == 0:
        raise ValueError("At least one image is required.")

    train = combine([describe(img, np.asarray(train_fn(img.copy()))) for img in images])
    serve = combine([describe(img, np.asarray(serve_fn(img.copy()))) for img in images])

    return compare(train, serve)

def format_report(report: dict) -> str:
    symbols = {"match": "OK", "mismatch": "MISMATCH", "unknown": "?"}
    lines = []

    for key, row in report.items():
        symbol = symbols[row['status']]
        lines.append(f"{symbol:<9} {key}: {row['train']} -> {row['serve']}")

    return "\n".join(lines)