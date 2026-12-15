from functools import lru_cache

import cv2
import numpy as np

N = 768
PAD = 48


@lru_cache(maxsize=4)
def mask():
    size = N + 2 * PAD
    x = np.fft.rfftfreq(size, 1 / N).astype("f")[None]
    y = np.fft.fftfreq(size, 1 / N).astype("f")[:, None]
    r = np.hypot(x, y)
    m = np.tanh(x / 12) * np.tanh(y / 12)
    return m * np.clip((155 - r) / 50, 0, 1)


def contrast(z):
    """Return the difference of the two diagonal components whose sum is z."""
    a = cv2.resize(z, (N, N), interpolation=cv2.INTER_AREA)
    padded = cv2.copyMakeBorder(a, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101)
    d = np.fft.irfft2(np.fft.rfft2(padded) * mask())
    return cv2.resize(d[PAD:-PAD, PAD:-PAD], z.shape[::-1], interpolation=cv2.INTER_CUBIC)


def expand(g, shape):
    return cv2.resize(g.astype("f"), shape[::-1], interpolation=cv2.INTER_LINEAR)


def combine(z, d, mean, difference):
    avg = expand(mean, z.shape)
    diff = expand(difference, z.shape)
    return np.clip(avg * z + diff * d, -9, 9)
