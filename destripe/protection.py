from functools import lru_cache

import cv2
import numpy as np

from . import amplitude as amp

step = amp.step
luma = np.array([0.299, 0.587, 0.114], np.float32)
GRID, PAD = 512, 40


def pool(a):
    return amp.pool(amp.shrink(a, GRID), 6)


def rms(a):
    return np.sqrt(np.maximum(0, pool(a * a)))


@lru_cache(maxsize=1)
def filters():
    # Frequencies are in cycles per image.
    freq = abs(np.fft.fftfreq(GRID + 2 * PAD, 1 / GRID)).astype("f")
    axis = np.minimum(freq[:, None], freq[None, :])
    radial = np.hypot(freq[:, None], freq[None, :])

    def sector(lo, start, end):
        return step((axis - lo + 10) / 15) * step((radial - start + 13) / 24) * step((end + 7 - radial) / 24)

    return sector(13, 28, 100), sector(25, 46, 85)


def diagonal_support(m):
    z = amp.shrink(m, GRID)
    spectrum = np.fft.fft2(np.pad(z, PAD, "reflect"))
    total = rms(z)

    def fraction(mask):
        x = np.fft.ifft2(spectrum * mask).real[PAD:-PAD, PAD:-PAD]
        return rms(x) / (total + 0.01)

    broad, core = (fraction(mask) for mask in filters())
    return np.maximum(step((core - 0.43) / 0.17), step((broad - 0.74) / 0.15)), total


def tone_support(rgb, m):
    x = amp.shrink(rgb, 2 * GRID) @ luma
    delta = amp.shrink(m, 2 * GRID)
    dx, dy = amp.gradient(x)
    w = 1 / (1 + (dx * dx + dy * dy) / 6)
    u = x - amp.blur(x, 5.5)
    v = delta - amp.blur(delta, 5.5)

    alignment = pool(u * v * w) / np.sqrt((pool(u * u * w) + 0.05) * (pool(v * v * w) + 0.05))
    quiet = pool(1 / (1 + (x - amp.blur(x, 0.84)) ** 2 / 0.5))
    return step((alignment - 0.52) / 0.23), step((0.82 - quiet) / 0.22)


def retention(rgb, m):
    support, level = diagonal_support(m)
    copied, detail = tone_support(rgb, m)

    colour = amp.shrink(amp.colour(rgb, m)["gentle"], GRID)
    colour_risk = step((colour - 0.035) / 0.19) * (1 - step((level - 2.45) / 1.6))

    relief_risk = copied * (1 - step((level - 1.65) / 1.4))
    isolated = (1 - support) * (1 - step((level - 3.2) / 1.2))
    shape_risk = detail * np.maximum(isolated, relief_risk)
    risk = np.maximum(shape_risk, colour_risk)
    return amp.blur(1 - 0.85 * risk, 2.25)


def protect(rgb, m):
    factor = cv2.resize(retention(rgb, m), m.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return m * factor
