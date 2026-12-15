import cv2
import numpy as np

from .orientation import N, contrast


def resize(x, n):
    return cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def pool(x, radius=4):
    width = 2 * round(1.22 * radius) + 1
    t = resize(x, N // 2)
    return cv2.blur(cv2.blur(t, (width, width)), (width, width))


def grad(x):
    s = blur(x, 0.66)
    return tuple(cv2.Sobel(s, -1, i, 1 - i, scale=0.125) for i in (1, 0))


def dot(g, h):
    return g[0] * h[0] + g[1] * h[1]


def root(z):
    return np.sqrt(np.maximum(0, z))


def tangent(r):
    hx, hy = grad(r - blur(r, 2.8))
    power = hx * hx + hy * hy
    wt = 1 / (1 + power / 25)

    def sm(x):
        return cv2.blur(cv2.blur(x * wt, (9, 9)), (9, 9))

    a, b = sm(hx * hx - hy * hy), sm(2 * hx * hy)
    theta = 0.5 * np.arctan2(b, a)
    return (-np.sin(theta), np.cos(theta)), np.hypot(a, b) / (sm(power) + 0.08)


def fit(a, b, cross, x, y):
    return (x * b - cross * y) / np.maximum(0.0001, a * b - cross * cross)


def measure(rgb, z, d):
    x = resize(rgb, N)
    h = resize(z, N)
    residual = x @ np.array([0.299, 0.587, 0.114], "f") - h
    r = grad(residual)
    fine = residual - blur(residual, 0.9)
    v, coherence = tangent(residual)
    chroma = [grad(x[..., i] - x[..., 1]) for i in (0, 2)]
    rt = dot(r, v)
    p = dot(r, r)
    wr = 1 / (1 + p / 3.24)
    wt = 1 / (1 + (rt / 0.8) ** 2)
    split = resize(d, N)
    parts = [(h + split) * 0.5, (h - split) * 0.5]
    gradients = [grad(t) for t in parts]
    gt = [dot(g, v) for g in gradients]
    energies = [dot(g, g) for g in gradients]
    slopes = [pool(wr * dot(g, r)) for g in gradients]
    weighted = [pool(wr * e) + 0.01 for e in energies]
    along = [pool(wt * t * t) + 0.008 for t in gt]
    tangent_slopes = [pool(wt * t * rt) for t in gt]
    ab = pool(wr * dot(*gradients))
    ab_t = pool(wt * gt[0] * gt[1])
    rr = pool(wr * p) + 0.02
    rr_t = pool(wt * rt * rt) + 0.01
    both = sum(energies)
    quiet = 1 / (1 + cv2.blur(fine * fine, (3, 3)))
    a = grad(h)
    original = (a[0] + r[0], a[1] + r[1])
    total = dot(a, a)
    colour_energy = [pool(wr * dot(c, c)) + 0.015 for c in chroma]
    colour_r = [pool(wr * dot(c, r)) / root(e * rr) for c, e in zip(chroma, colour_energy)]
    shared = {
        "power": root(pool(both)),
        "far_power": root(pool(both, 14)),
        "activity": pool(quiet),
        "calm": pool(1 / (1 + p / 0.5)),
        "far_quiet": pool(quiet / (1 + dot(original, original) / 1.6), 14) / (pool(quiet, 14) + 0.02),
        "coherence": pool(coherence),
        "skew": ab / root(weighted[0] * weighted[1]),
        "edge": pool(1 / (1 + (rt / 3) ** 2)),
        "colour": np.log1p(root(sum(colour_energy) / (pool(wr * total) + 0.04))),
        "survival": pool(wr * dot(a, r)) / (pool(wr * total) + 0.025),
        "fine": pool(1 / (1 + fine * fine / 6)),
    }
    directions = []
    for i in (0, 1):
        j = 1 - i
        g, t, e = gradients[i], gt[i], energies[i]
        cg = [pool(wr * dot(c, g)) / root(ce * weighted[i]) for c, ce in zip(chroma, colour_energy)]
        directions.append(
            {
                "level": root(pool(e)),
                "share": pool(e) / (pool(both) + 0.04),
                "far_share": pool(e, 14) / (pool(both, 14) + 0.04),
                "slope": fit(weighted[i], weighted[j], ab, slopes[i], slopes[j]),
                "slope_cos": slopes[i] / root(weighted[i] * rr),
                "tangent": fit(along[i], along[j], ab_t, tangent_slopes[i], tangent_slopes[j]),
                "tangent_cos": tangent_slopes[i] / root(along[i] * rr_t),
                "align": pool(coherence * (2 * t * t - e)) / (pool(e) + 0.012),
                "colour_match": dot(cg, colour_r),
                "colour_cos": root(dot(cg, cg)),
                "support": weighted[i] / (pool(e) + 0.04),
                "frequency": root(pool(e) / (pool(parts[i] ** 2) + 0.06)),
                "copy": pool(dot(g, r)) / root((pool(p) + 0.05) * (pool(e) + 0.02)),
            }
        )
    return shared, directions


def readings(rgb, z, d, bank):
    from . import spectral

    shared, sides = measure(rgb, z, d)
    a = rgb @ np.array([0.299, 0.587, 0.114], "f")
    alternative = spectral.infer(a, bank)
    other = contrast(alternative)
    p, q = resize(z, N), resize(d, N)
    for sign, branch in zip((1, -1), sides):
        template = 0.5 * (p + sign * q)
        check = resize(0.5 * (alternative + sign * other), N)
        cross = pool(template * check)
        base = pool(template * template) + 0.045
        power = pool(check * check) + 0.045
        branch.update(
            native_gain=cross / base,
            native_cos=cross / root(power * base),
            native_ratio=np.log(power / base),
            native_size=root(power),
        )
    return {**shared, **{n: np.stack([s[n] for s in sides]) for n in sides[0]}}
