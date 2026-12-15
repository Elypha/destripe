import cv2
import numpy as np


def shrink(a, n=384):
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def pool(a, s):
    w = 2 * round(1.22 * s) + 1
    return cv2.blur(cv2.blur(a, (w, w)), (w, w))


def gradient(a):
    sm = blur(a, 0.66)
    return [cv2.Sobel(sm, -1, i, 1 - i, scale=0.125) for i in (1, 0)]


def rms(a):
    return np.sqrt(np.maximum(a, 0))


def colour(obs, z):
    h = shrink(z, 768)
    x = shrink(obs, 768)
    a = x @ np.array([0.299, 0.587, 0.114], "f") - h
    red = gradient(x[..., 0] - x[..., 1])
    blue = gradient(x[..., 2] - x[..., 1])
    d, v = gradient(h), gradient(a)

    def energy(x, y):
        return x[0] * y[0] + x[1] * y[1]

    def pool4(x):
        return pool(shrink(x), 4)

    def corr(x, y, w):
        den = (pool4(w * energy(x, x)) + 0.01) * (pool4(w * energy(y, y)) + 0.01)
        return pool4(w * energy(x, y)) / rms(den)

    out = {}
    gentle = 1 / (1 + energy(v, v) / 4)
    for name, w in [("full", 1), ("gentle", gentle)]:
        rc, bc = corr(d, red, w), corr(d, blue, w)
        out[name] = rc * corr(v, red, w) + bc * corr(v, blue, w)

    chroma = pool4(gentle * (energy(red, red) + energy(blue, blue)))
    out["chroma_ratio"] = rms(chroma / (pool4(gentle * energy(d, d)) + 0.01))
    return out


def measure(a, j, z):
    def near(t):
        return pool(shrink(t), 4)

    def far(t):
        return pool(shrink(t), 14)

    h = shrink(z, 768)
    r = shrink(a, 768) - h
    vx, vy = gradient(h)
    rx, ry = gradient(r)
    fine = (r - blur(r, 0.9)) ** 2
    rough = r - blur(r, 1.9)

    hx, hy = gradient(r - blur(r, 2.8))
    w = 1 / (1 + (hx * hx + hy * hy) / 25)
    X = pool((hx * hx - hy * hy) * w, 3)
    Y = pool(2 * hx * hy * w, 3)
    T = pool((hx * hx + hy * hy) * w, 3)
    angle = 0.5 * np.arctan2(Y, X)
    c, s = np.cos(angle), np.sin(angle)
    coherence = np.hypot(X, Y) / (T + 0.08)
    along = vy * c - vx * s
    across = vx * c + vy * s
    residual = ry * c - rx * s
    wt = 1 / (1 + (residual / 0.8) ** 2)

    g2 = rx * rx + ry * ry
    k2 = vx * vx + vy * vy
    edge = 1 / (1 + rough * rough)
    gentle = 1 / (1 + g2 / 1.8**2)
    quiet = 1 / (1 + pool(fine, 1.3))
    return {
        "quiet_slopes": far(quiet / (1 + ((rx + vx) ** 2 + (ry + vy) ** 2) / 1.6)) / (far(quiet) + 0.02),
        "field_rms_far": rms(far(k2)),
        "tangent_fit": near(residual * wt * along) / (near(wt * along * along) + 0.012),
        "alignment_far": far(coherence * (along * along - across * across)) / (far(k2) + 0.01),
        "first_rms": rms(pool(shrink(j) ** 2, 4)),
        "fine_support": near(1 / (1 + pool(fine, 1.3) / 6)),
        "tangent_support": near(1 / (1 + (residual / 3) ** 2)),
        "flat_residual": near(edge / (1 + g2 / 2.35)) / (near(edge) + 0.015),
        "slope_fit": near(gentle * (rx * vx + ry * vy)) / (near(gentle * k2) + 0.025),
        "alignment": near(coherence * (along * along - across * across)) / (near(k2) + 0.01),
        "coherence": near(coherence),
        "field_rms": rms(near(k2)),
    }


features = (
    "quiet_slopes",
    "field_rms_far",
    "tangent_fit",
    "alignment_far",
    "first_rms",
    "fine_support",
    "tangent_support",
    "flat_residual",
    "slope_fit",
)


def basis(data, centre, scale):
    x = np.stack([data[n] for n in features], -1)
    x = np.clip((x - centre) / scale, -3.0, 3.0)
    i, j = np.triu_indices(len(features))
    return np.concatenate([np.ones_like(x[..., :1]), x, 0.6 * x[..., i] * x[..., j]], -1)


def predict(data, model):
    centre, scale, coef = model
    return 1 + basis(data, centre, scale) @ coef


def step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def gains(data, model):
    g = predict(data, model)
    floor = 1 - 0.6 * np.clip((1 - data["tangent_support"]) * 10, 0, 1)
    limit = 1 + np.clip(3 * data["tangent_fit"], 0, 2)
    empirical = np.clip(g, floor, limit)

    line = step((-data["alignment"] - 0.17) / 0.30) * step((data["coherence"] - 0.47) / 0.36)
    colour = step((np.maximum(data["gentle"], 0.55 * data["full"]) - 0.08) / 0.24)
    support = step((data["field_rms"] - 0.11) / 0.28)

    relative = step((data["chroma_ratio"] - 0.65) / 1.35)
    risk = 1 - (1 - line) * (1 - colour * relative)

    agreement = step((data["coherence"] - 0.65) / 0.30)
    ceiling = 1 + np.clip((3 - 2 * agreement) * data["tangent_fit"], 0, 2)

    candidate = np.minimum(empirical, ceiling)
    adjusted = candidate - risk * np.maximum(0, candidate - 0.78)
    return blur(1 + support * (adjusted - 1), 1.6)


def apply(z, g):
    return np.clip(z * cv2.resize(g, z.shape[::-1], interpolation=cv2.INTER_LINEAR), -9, 9)


def gain_maps(rgb, j, z, model):
    a = rgb @ np.array([0.299, 0.587, 0.114], "f")
    data = measure(a, j, z)
    data.update(colour(rgb, z))
    return gains(data, model)


def estimate(rgb, j, z, model):
    return apply(z, gain_maps(rgb, j, z, model))
