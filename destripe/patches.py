import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def estimate(a, bank, n=384, k=9, step=16, tile=28, sigma=3.65, power=2.4, robust=9.0):
    small = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    white, unwhite = bank
    pad = (tile - step) // 2
    border = pad + k // 2
    padded = np.pad(small, border, mode="reflect")
    patches = windows(padded, (k, k))
    values = np.zeros_like(patches)
    window = np.hanning(tile + 2)[1:-1].astype("f")
    wt = window[:, None] * window[None, :]
    base = np.zeros_like(patches[:, :, 0, 0])
    activity = np.zeros((n, n), dtype="f")
    for y in range(0, n, step):
        batch = windows(patches[y : y + tile], (tile, tile), axis=(0, 1))[0, ::step]
        z = batch.transpose(0, 3, 4, 1, 2).reshape(n // step, tile * tile, -1).copy()
        z -= z.mean(2, keepdims=True)
        f = z @ white

        energy = np.mean(f * f, axis=-1)
        centre = energy.reshape(-1, tile, tile)[:, pad : pad + step, pad : pad + step]
        activity[y : y + step] = centre.transpose(1, 0, 2).reshape(step, n)
        weight = 1 / (1 + (energy / robust**2) ** 1.3)
        v = f.transpose(0, 2, 1) @ (f * weight[..., None])
        v /= weight.sum(axis=1)[:, None, None]

        d, q = np.linalg.eigh(v)
        filt = 1 / (1 + (np.maximum(0, d) / (sigma * sigma)) ** power)
        u = (((f @ q) * filt[:, None, :]) @ q.transpose(0, 2, 1)) @ unwhite
        u *= np.minimum(1, 1.5 * weight**0.45)[..., None]
        block = u.reshape(-1, tile, tile, k, k) * wt[None, :, :, None, None]
        for i, x in enumerate(range(0, n, step)):
            values[y : y + tile, x : x + tile] += block[i]
            base[y : y + tile, x : x + tile] += wt
    values /= base[..., None, None]
    out = np.zeros_like(padded)
    for i in range(k):
        for j in range(k):
            out[i : i + len(base), j : j + len(base)] += values[:, :, i, j]
    z = out[border:-border, border:-border] / (k * k)
    expand = lambda f: cv2.resize(f, a.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return expand(z), expand(cv2.GaussianBlur(np.sqrt(activity), (0, 0), 1.3))


def mix(a, d, bank):
    def ramp(t):
        u = np.clip(t, 0, 1)
        return u * u * (3 - 2 * u)

    z, energy = estimate(a, bank, sigma=4.2, robust=10)
    p = 1.23 * z
    local = ramp((energy - 9.0) / 20.0)
    smooth = ramp((3.3 - energy) / 1.65)
    contrast = np.sqrt(cv2.GaussianBlur(p * p, (0, 0), 8.0))
    weight = 0.68 + 0.32 * ramp((contrast - 0.5) / 1.1)
    broad = weight * p
    broad += smooth * 0.54 * (d - 0.54 * broad) * ramp((contrast - 0.46) / 1.2)
    result = (1 - local) * broad + local * d
    result = np.clip(result, -8.0, 8.0)
    return result, p, local


def confidence(e, d, p, w):
    def ramp(t):
        u = np.clip(t, 0, 1)
        return u * u * (3 - 2 * u)

    def pool(t):
        x = cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(x, (0, 0), 4.4), d.shape[::-1])

    pp, dd, dp = pool(p * p), pool(d * d), pool(d * p)
    cc = dp / np.sqrt((pp + 0.008) * (dd + 0.008))

    common = ramp((cc - 0.30) / 0.49) * ramp((np.sqrt(np.maximum(dp, 0)) - 0.41) / 1.12)
    amplitude = ramp((np.sqrt(dd) - 1.88) / 0.83)
    local = amplitude * ramp((cc - 0.04) / 0.27)
    broad = ramp((np.sqrt(pp) - 0.78) / 0.95) * ramp((1.56 - np.sqrt(dd)) / 0.93)
    regular = ramp((0.16 - w) / 0.16) * ramp((0.24 - pool(w)) / 0.23)

    t = np.maximum(regular, np.maximum(common, np.maximum(local, broad)))
    return e * (0.14 + 0.86 * t)
