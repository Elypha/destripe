import cv2
import numpy as np

N = 384


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def resize(a, n):
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def smooth(a, s=7):
    k = round(s * 2.4) // 2 * 2 + 1
    return cv2.blur(cv2.blur(a, (k, k)), (k, k))


def signals(a):
    z = resize(a, N * 2)
    y = blur(z, 0.62)
    dx, dy = (cv2.Sobel(y, -1, i, 1 - i, scale=0.125) for i in (1, 0))
    power = dx * dx + dy * dy
    weight = 1 / (1 + power / 16)
    fine = z - blur(z, 0.85)
    detail = blur(z, 0.85) - blur(z, 3.7)
    quiet = smooth(1 / (1 + (fine / 0.6) ** 2), 9)
    calm = smooth(1 / (1 + (detail / 1.2) ** 2), 10)

    for t in (0.64, 1.75, 4.5):
        for d in (dx, dy):
            yield d / (1 + (d / t) ** 2)

    X = smooth((dx * dx - dy * dy) * weight, 4)
    Y = smooth((2 * dx * dy) * weight, 4)
    S = smooth(power * weight, 4) + 0.2
    tx = dx * (1 - X / S) - dy * Y / S
    ty = dy * (1 + X / S) - dx * Y / S
    cutoff = 1 / (1 + (tx * tx + ty * ty) / 18)
    yield tx * cutoff
    yield ty * cutoff
    for d in (dx, dy):
        t = d / (1 + power / 6)
        yield t
        yield t * quiet
        yield t * calm

    for step in (2, 5):

        def sample(x, d):
            return np.roll(y, (d, x), axis=(0, 1))

        for x, d in [(step, 0), (0, step), (step, step), (-step, step)]:
            p, m = sample(x, d) - y, sample(-x, -d) - y
            v = -(p + m) * 0.5
            yield v / (1 + (p * p + m * m) / (9 + step * step))
        dxy = (sample(step, step) + sample(-step, -step) - sample(step, -step) - sample(-step, step)) * 0.25
        d2 = (sample(step, 0) + sample(-step, 0) - sample(0, step) - sample(0, -step)) * 0.25
        for t in (dxy, d2):
            yield t / (1 + (t / (0.8 + step * 0.19)) ** 2)
    yield detail / (1 + (detail / 4) ** 2)
    yield fine / (1 + (fine / 2) ** 2)


def fft(a):
    return np.fft.fftshift(np.fft.fft2(resize(a, N))) / N


def infer(a, bank):
    # Keep the zero channels in place to preserve summation order.
    channels = (*range(4, 31), 32)
    products = np.zeros_like(bank)
    for i, measure in zip(channels, signals(a), strict=True):
        products[..., i] = fft(measure) * bank[..., i]
    spectrum = np.sum(products, axis=-1)
    t = np.fft.ifft2(np.fft.ifftshift(spectrum) * N).real
    return cv2.resize(t, a.shape[::-1], interpolation=cv2.INTER_CUBIC)
