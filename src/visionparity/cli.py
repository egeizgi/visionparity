import argparse
import sys
import numpy as np

from .diagnose import compare, describe, format_report

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="visionparity")
    commands = parser.add_subparsers(dest="command", required=True)

    compare_parser = commands.add_parser("compare", help="compare two saved arrays")
    compare_parser.add_argument("train", help="training output (.npy)")
    compare_parser.add_argument("serve", help="serving output (.npy)")
    compare_parser.add_argument("--original", required=True, help="original image file")

    args = parser.parse_args(argv)


    try:
        original = load_image(args.original)
        train = load_array(args.train)
        serve = load_array(args.serve)
        report = compare(describe(original, train), describe(original, serve))
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    
    print(format_report(report))

    for row in report.values():
        if row["status"] == "mismatch":
            return 1
    return 0

def load_image(path: str) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            'The command line needs OpenCV and Pillow. '
            'Install them with: pip install "visionparity[resize]"'
        ) from error
    return np.array(Image.open(path).convert("RGB"))

def load_array(path: str) -> np.ndarray:
    try:
        array = np.load(path)
    except (ValueError, EOFError) as error:
        raise ValueError(f"{path} is not a valid .npy file.") from error

    if not isinstance(array, np.ndarray):
        raise ValueError(f"{path} is not a valid .npy file.")
    return array