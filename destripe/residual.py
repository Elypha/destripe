import cv2
import numpy as np

from . import spectral as sp


def step(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def support(a, j, p):
    def native(z):
        return cv2.resize(z, a.shape[::-1], interpolation=cv2.INTER_LINEAR)

    def pool(z, s=6):
        return sp.smooth(z, s)

    x = sp.resize(a - j, sp.N)
    d = sp.resize(j, sp.N)
    b = sp.resize(p, sp.N)
    tone = x - sp.blur(x, 2.55)

    bb = pool(b * b)
    tt = pool(tone * tone)
    cc = pool(tone * b) / np.sqrt((tt + 0.02) * (bb + 0.002))
    protect = step((abs(cc) - 0.27) / 0.37) * step((np.sqrt(tt) - 0.9) / 2.45)

    amp = np.sqrt(pool(d * d, 4.5))
    dx, dy = [cv2.Sobel(x, -1, i, 1 - i, scale=0.125) for i in (1, 0)]
    flat = pool(1 / (1 + (dx * dx + dy * dy) / 9.0))
    reliable = np.maximum(step((amp - 0.43) / 1.26), step((flat - 0.52) / 0.38))
    strength = (0.15 + 0.85 * reliable) * (1 - 0.98 * protect)
    return native(strength)


def descriptors(a, j, p):
    x = sp.resize(a, sp.N)
    d = sp.resize(j, sp.N)
    q = sp.resize(p, sp.N)

    def pool(v):
        return sp.smooth(v, 5)

    e = x - sp.blur(x, 2.5)
    vv = pool(e * e)
    dd = pool(d * d)
    pp = pool(q * q)
    y = sp.resize(a, 2 * sp.N)
    yr = y - sp.blur(y, 0.85)
    sm = sp.resize(yr * yr, sp.N)
    xx, yy = (cv2.Sobel(x, -1, i, 1 - i, scale=0.125) for i in (1, 0))
    power = xx * xx + yy * yy
    wt = 1 / (1 + power / 24)
    coh = np.hypot(pool((xx * xx - yy * yy) * wt), pool(2 * xx * yy * wt)) / (pool(power * wt) + 0.2)
    feats = [
        np.ones_like(x),
        dd / (dd + 2),
        pp / (pp + 0.4),
        pool(d * q) / np.sqrt((dd + 0.04) * (pp + 0.01)),
        pool(e * d) / np.sqrt((dd + 0.04) * (vv + 0.04)),
        pool(e * q) / np.sqrt((pp + 0.01) * (vv + 0.04)),
        pool(1 / (1 + sm / 0.42)),
        pool(1 / (1 + sm / 5)),
        pool(wt),
        coh,
        pool(1 / (1 + e * e / 3)),
        sp.smooth(1 / (1 + e * e / 0.24), 12),
        sp.smooth(1 / (1 + sm / 0.28), 12),
    ]
    return np.stack(feats, -1)


def refine(a, j, model, coeff):
    p = sp.infer(a - j, model)
    flags = descriptors(a, j, p)

    # Keep both channels through interpolation to preserve rounding.
    u = flags @ coeff.reshape(2, -1).T.astype("f")
    gain = cv2.resize(u, j.shape[::-1], interpolation=cv2.INTER_LINEAR)[:, :, 1]

    with np.errstate(invalid="ignore"):
        extra = support(a, j, p) * np.clip(p, -5, 5) * np.clip(gain, 0, 1.6)
    return np.clip(j + np.where(np.isfinite(extra), extra, 0), -9, 9)
