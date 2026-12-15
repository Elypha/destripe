import cv2
import numpy as np

from .observations import readings
from .orientation import combine, contrast

COMMON = (
    "power",
    "far_power",
    "activity",
    "calm",
    "far_quiet",
    "coherence",
    "skew",
    "edge",
    "colour",
    "survival",
    "fine",
)
SIDES = (
    "level",
    "share",
    "far_share",
    "slope",
    "slope_cos",
    "tangent",
    "tangent_cos",
    "align",
    "colour_match",
    "colour_cos",
    "support",
    "frequency",
    "copy",
    "native_gain",
    "native_cos",
    "native_ratio",
    "native_size",
)
CONTEXT = (
    "power",
    "far_power",
    "activity",
    "calm",
    "coherence",
    "colour",
    "survival",
    "level",
    "slope",
    "align",
)


def columns(data):
    a = np.stack([data[n] for n in COMMON], -1)
    b = np.stack([data[n] for n in SIDES], -1)
    return a, b


def base_features(shared, sides, centre, scale):
    m = len(COMMON)
    x = np.clip((shared - centre[:m]) / scale[:m], -3, 3)
    p, q = np.clip((sides - centre[m:]) / scale[m:], -3, 3)
    even = np.concatenate([x, (p + q) * 0.5], -1)
    odd = (p - q) * 0.5
    return even, odd


def basis(e, o):
    ones = np.ones_like(e[..., :1])
    even = [ones, e]
    odd = [o]

    idx = [(COMMON + SIDES).index(n) for n in CONTEXT]
    u = e[..., idx]
    i, j = np.triu_indices(len(idx))
    even.extend([0.5 * u[..., i] * u[..., j], 0.5 * o * o])
    odd.append((0.5 * u[..., None] * o[..., None, :]).reshape(*e.shape[:-1], -1))
    return np.concatenate(even, -1), np.concatenate(odd, -1)


def step(x):
    y = np.clip(x, 0, 1)
    return y * y * (3 - 2 * y)


def predict(m, data):
    even, odd = base_features(*columns(data), m["centre"], m["scale"])
    out = []
    for i in range(0, len(even), 32):
        a, b = basis(even[i : i + 32], odd[i : i + 32])
        out.append(np.stack([a @ m["average"], b @ m["difference"]]))
    common, direction = np.concatenate(out, 1)

    visible = step((data["power"] - 0.10) / 0.24) * (1 - step((data["calm"] - 0.60) / 0.36))
    strong_colour = step((data["colour"] - 0.50) / 0.60)
    same_edges = step((np.max(data["colour_match"], axis=0) - 0.09) / 0.30)
    protected = 1 - 0.88 * strong_colour * same_edges
    active = visible * (0.18 + 0.82 * (1 - step((data["coherence"] - 0.66) / 0.30)))

    def smooth(v):
        return cv2.GaussianBlur(v, (0, 0), 1.6)

    def centre(v):
        return 1 + smooth(active * np.clip(v, -0.4, 0.5) * np.where(v > 0, protected, 1))

    def offset(v):
        return smooth(visible * np.clip(v, -0.55, 0.55))

    agreement = step((data["native_cos"].mean(0) - 0.42) / 0.34)
    quiet = step((data["edge"] - 0.89) / 0.105)
    trust = agreement * (1 - quiet)
    return (1 + trust * (centre(common) - 1), trust * offset(direction))


def infer(rgb, z, bank, model):
    d = contrast(z)
    g, s = predict(model, readings(rgb, z, d, bank))
    return combine(z, d, g, s)
