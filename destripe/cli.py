import argparse
import os
import sys
from pathlib import Path

FORMATS = {".png", ".jpg", ".jpeg", ".webp"}


def image_pairs(paths, suffix, out=None):
    for arg in paths:
        path = Path(os.path.abspath(arg))
        if not path.is_dir():
            yield path, out or path.with_suffix(f".{suffix}.png")
            continue
        folder = out or path.with_name(f"{path.name}.{suffix}")
        for image in sorted(path.iterdir()):
            if image.suffix.lower() in FORMATS and image.is_file():
                name = image.name if image.suffix.lower() == ".png" else image.stem + ".png"
                yield image, folder / name


def main():
    parser = argparse.ArgumentParser(
        description="Reduce diagonal ripples in generated images while preserving highlights and shading.",
        epilog="a.png -> a.clean.png, images/ -> images.clean/. Strong mode uses .strong instead.",
        allow_abbrev=False,
    )
    parser.add_argument("inputs", nargs="+", metavar="INPUT", help="files or folders, in order")
    parser.add_argument("-o", "--out", type=Path, metavar="PATH", help="output file or folder for one input")
    parser.add_argument("--strong", action="store_true", help="apply stronger correction")
    args = parser.parse_intermixed_args()
    if args.out is not None and len(args.inputs) != 1:
        parser.error("-o requires exactly one input file or folder")

    # Set this before importing NumPy or OpenCV.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2
    from PIL import Image

    from .engine import process

    cv2.setNumThreads(2)
    errors = (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError, cv2.error)
    suffix = "strong" if args.strong else "clean"
    status = 0
    for source, target in image_pairs(args.inputs, suffix, args.out):
        print(source, file=sys.stderr, flush=True)
        try:
            image, meta = process(source, strong=args.strong)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                image.save(stream, format="PNG", compress_level=3, **meta)
            print(target, flush=True)
        except errors as exc:
            print(f"Failed to process {source} ({exc})", file=sys.stderr)
            status = 1
    return status
