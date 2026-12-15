import cv2
import numpy as np


def gauss(a, scale):
    return cv2.GaussianBlur(a, (0, 0), scale)


def fixed_pattern(a, mask):
    h, w = a.shape
    low = mask & (np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)) < 0.14)
    high = mask & ~low

    def transfer(s):
        k = cv2.getGaussianKernel(8 * s + 1, s).ravel()
        u = np.roll(np.pad(k, (0, h - len(k))), -4 * s)
        v = np.roll(np.pad(k, (0, w - len(k))), -4 * s)
        return np.fft.fft(u).real[:, None] * np.fft.rfft(v).real[None, :]

    H = np.where(low, transfer(1) - transfer(4), 1 - transfer(1))
    d = gauss(a, 1) - gauss(a, 4)
    wt = 1 / (1 + 1.5 * cv2.boxFilter(d * d, -1, (13, 13)))
    wt[:16] = wt[-16:] = wt[:, :16] = wt[:, -16:] = 0
    wt /= wt.mean()

    def measure(b):
        sm = gauss(b, 1)
        f = np.zeros(mask.shape, dtype=np.complex64)
        f[low] = np.fft.rfft2(wt * (sm - gauss(b, 4)))[low]
        f[high] = np.fft.rfft2(wt * (b - sm))[high]
        return f[mask]

    original = measure(a)
    residual = original.copy()
    model = np.zeros(mask.shape, dtype=np.complex64)
    for _ in range(5):
        model[mask] += residual / H[mask]
        estimate = np.fft.irfft2(model, s=a.shape)
        residual = measure(a - estimate)
    return estimate
