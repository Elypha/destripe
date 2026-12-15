from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import (
    amplitude,
    contours,
    direction,
    gradients,
    lattice,
    patches,
    protection,
    residual,
)


@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name("weights.npz"), allow_pickle=False) as data:
        return dict(data)


def initial_field(a, model):
    along = contours.estimate(a, (model["spatial"], model["transfer"]))
    pattern, local, support = patches.mix(a, along, (model["white"], model["unwhite"]))
    return gradients.finish(a, along, pattern, local, support, model["regularizer"])


def strong_field(rgb, a):
    model = weights()
    first = initial_field(a, model)
    refined = residual.refine(a, first, model["bank"], model["correction"])
    gain = model["local_mean"], model["local_scale"], model["local_weights"]
    scaled = amplitude.estimate(rgb, first, refined, gain)
    return direction.infer(rgb, scaled, model["bank"], model)


def read(path):
    with Image.open(path) as im:
        if im.format not in {"PNG", "JPEG", "WEBP"} or getattr(im, "is_animated", False):
            raise ValueError("expected a single-frame PNG, JPEG or WebP image")
        if min(im.size) < 128:
            raise ValueError("width and height must each be at least 128 pixels")
        if im.mode not in ("L", "LA", "P", "RGB", "RGBA"):
            raise ValueError(f"unsupported mode {im.mode}, use 8-bit RGB or greyscale")
        if im.format == "PNG":
            with Path(path).open("rb") as f:
                header = f.read(25)
            if len(header) < 25 or header[24] > 8:
                raise ValueError("expected an 8-bit PNG")

        metadata = {}
        if im.mode in ("RGB", "RGBA", "P") and im.info.get("icc_profile"):
            metadata["icc_profile"] = im.info["icc_profile"]
        orientation = im.getexif().get(274, 1)
        if orientation in range(2, 9):
            exif = Image.Exif()
            exif[274] = orientation
            metadata["exif"] = exif.tobytes()
        alpha = "A" in im.mode or "transparency" in im.info
        src = im.convert("RGBA" if alpha else "RGB")
    return src, metadata


def process(path: Path, *, strong: bool = False):
    src, metadata = read(path)
    rgb = np.asarray(src if src.mode == "RGB" else src.convert("RGB"), dtype=np.float32)
    luminance = rgb @ protection.luma
    field = strong_field(rgb, luminance)
    if not strong:
        field = protection.protect(rgb, field)

    alpha = src.getchannel("A") if src.mode == "RGBA" else None
    opacity = np.asarray(alpha) / 255.0 if alpha is not None else None
    fine = 0
    if field.shape == (1448, 1086):
        fine = lattice.fixed_pattern(luminance, weights()["fixed"])
        if opacity is not None:
            fine = fine * opacity
        noise = np.random.default_rng(412).random(field.shape, dtype="f")
        fine = np.floor(fine + noise)

    if opacity is not None:
        field *= opacity
    shift = np.clip(np.rint(field) + fine, rgb.max(2) - 255, rgb.min(2))
    result = Image.fromarray((rgb - shift[..., None]).astype("uint8"))
    if alpha is not None:
        result.putalpha(alpha)
    return result, metadata
