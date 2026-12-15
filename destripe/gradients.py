import cv2
import numpy as np

from .contours import full, g, ramp, size
from .patches import confidence


def estimate(a, reg, lam=0.075, tau=1.7):
    y = size(a, 1024)
    dx, dy = [cv2.Sobel(g(y, 0.65), -1, i, 1 - i, scale=0.25) for i in (1, 0)]

    def reduce(f):
        return cv2.resize(f, (512, 512), interpolation=cv2.INTER_AREA)

    def grad(v):
        return (
            0.5 * (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)),
            0.5 * (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)),
        )

    def div(x, y):
        return 0.5 * (np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1) + np.roll(y, 1, axis=0) - np.roll(y, -1, axis=0))

    def fft(z, f):
        return np.fft.irfft2(np.fft.rfft2(z) * f)

    yy, xx = np.indices(reg.shape, dtype="f")
    step = np.sin(2 * np.pi * xx / 512) ** 2 + np.sin(2 * np.pi * yy / 512) ** 2
    pre = 1 / (lam * reg + 0.32 * step)
    v = np.zeros((512, 512), "f")
    for j in range(4):
        vx, vy = grad(v)
        gx = dx - full(vx, y)
        gy = dy - full(vy, y)
        wx = 1 / (1 + (gx / tau) ** 2)
        wy = 1 / (1 + (gy / tau) ** 2)
        rhs = div(reduce(wx * dx), reduce(wy * dy))
        px, py = reduce(wx), reduce(wy)

        def apply(z, px=px, py=py):
            zx, zy = grad(z)
            return div(px * zx, py * zy) + fft(z, lam * reg)

        err = rhs - apply(v)
        u = fft(err, pre)
        s = (err * u).sum()
        for i in range(6):
            h = apply(u)
            alpha = s / ((u * h).sum() + 1e-7)
            v += alpha * u
            err -= alpha * h
            b = fft(err, pre)
            sn = (err * b).sum()
            u = b + sn / (s + 1e-7) * u
            s = sn
    return full(v, a)


def finish(a, d, e, p, w, reg):
    f = confidence(e, d, p, w)
    y = estimate(a - f, reg, lam=0.26, tau=1.05)

    support = ramp(cv2.GaussianBlur(w, (0, 0), 5.0) / 0.58)
    rms = np.sqrt(cv2.GaussianBlur(f * f, (0, 0), 10.0))
    smooth = cv2.GaussianBlur(a, (0, 0), 0.82)
    dx, dy = [cv2.Sobel(smooth, -1, i, 1 - i, scale=0.125) for i in (1, 0)]
    coverage = cv2.GaussianBlur(1 / (1 + (dx * dx + dy * dy) / 5.0), (0, 0), 9.0)
    trust = (0.16 + 0.84 * ramp((coverage - 0.1) / 0.36)) * (1 - 0.85 * ramp((rms - 1.2) / 1.1))
    h = 2.65 * np.tanh(y / 3.0) * support * trust
    return np.clip(f + h, -8.0, 8.0)
