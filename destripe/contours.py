import cv2
import numpy as np


def g(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def size(a, n):
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def ramp(a):
    t = np.clip(a, 0, 1)
    return t * t * (3 - 2 * t)


def measure(a):
    """Return the residual, support, edge weights and directional coherence."""
    s = 1024
    a = size(a, s)
    sm = g(a, 0.88)
    dx, dy = [cv2.Sobel(sm, -1, i, 1 - i, scale=0.125) for i in (1, 0)]
    mag = dx * dx + dy * dy
    wt = 1 / (1 + mag / 28)

    def ten(z):
        return g(z * wt, 6)

    xx, xy, yy = ten(dx * dx), ten(dx * dy), ten(dy * dy)
    phi = 0.5 * np.arctan2(2 * xy, xx - yy)
    tx, ty = -np.sin(phi), np.cos(phi)
    an = np.hypot(xx - yy, 2 * xy) / (xx + yy + 0.55)
    valid = 1 / (1 + (mag / 22) ** 2)
    q = g(valid, 1.05)
    b = g(a * valid, 1.05) / np.maximum(q, 1e-6)

    y, x = np.indices(b.shape, dtype="f")

    def hop(v, u, r):
        return cv2.remap(v, u, r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    den = q.copy()
    moment = tilt = total = cross = 0
    for sign in [-1, 1]:
        ux, uy = x, y
        vx, vy = tx * sign, ty * sign
        live = 1.0
        for i in range(2, 23, 2):
            ux = ux + vx * 2
            uy = uy + vy * 2
            a1, a2 = hop(tx, ux, uy), hop(ty, ux, uy)
            orient = np.sign(vx * a1 + vy * a2)
            vx, vy = a1 * orient, a2 * orient
            diff = hop(b, ux, uy) - b
            qp = hop(q, ux, uy)
            live = live * ramp((qp - 0.02) / 0.47) / (1 + (diff / 24) ** 4)
            u = i / 9 * sign
            w = live * qp * np.float32(np.exp(-0.5 * u * u)) / (1 + (diff / 14) ** 4)
            den += w
            moment += w * u * u
            tilt += w * u
            total += w * diff
            cross += w * diff * u
    c = den * moment - tilt * tilt
    d = (tilt * cross - moment * total) / np.maximum(c, 0.001)
    weight = q * ramp((den - 2) / 5) * ramp((c / np.maximum(den**2, 0.001) - 0.04) / 0.23)

    norm = g(valid, 7)
    isotropic = b - g(a * valid, 7) / np.maximum(norm, 1e-6)
    mix = ramp((an - 0.10) / 0.42)
    d = d * mix + isotropic * (1 - mix)
    return d, weight, valid, an


def full(z, a):
    return cv2.resize(z, a.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def solve(data, bank, reg=0.115, steps=16):
    """Minimise sum(obs * (d - H eps)^2) + reg * ||eps||^2."""
    d, weight, _, _ = data
    W, F = bank
    obs = weight / (1 + (d / 5) ** 4)
    p = size(obs, 256)
    z = size(obs * d, 256)

    def forward(b):
        return np.sum(W * np.fft.irfft2(F * np.fft.rfft2(b)), axis=0)

    def adjoint(b):
        return np.fft.irfft2(np.sum(F * np.fft.rfft2(W * b), axis=0))

    epsilon = np.zeros_like(p)
    r = adjoint(z)
    u = r.copy()
    rr = (r * r).sum()
    for _ in range(steps):
        h = adjoint(p * forward(u)) + reg * u
        alpha = rr / ((u * h).sum() + 1e-10)
        epsilon += alpha * u
        r -= alpha * h
        next_rr = (r * r).sum()
        u = r + next_rr / (rr + 1e-12) * u
        rr = next_rr
    return forward(epsilon)


def project_correction(a, data, delta):
    d, weight, v, an = data
    pred = full(delta, d)
    wt = weight / (1 + (d / 5) ** 4)

    def integrate(z):
        return g(z, 11)

    aa = integrate(pred * pred * wt)
    ab = integrate(pred * d * wt)
    bb = integrate(d * d * wt)
    quality = ab / np.sqrt((aa + 0.001) * (bb + 0.003))
    scale = np.clip(ab / (aa + 0.002), 0.8, 3.0)
    signal = scale * pred
    middle = g(wt * d, 0.86) / np.maximum(g(wt, 0.86), 0.08)
    match = np.sign(signal) * np.clip(middle * np.sign(signal), 0, abs(signal) * 3.4)

    contrast = g(weight * np.minimum(100, d * d), 5) / np.maximum(g(weight, 5), 0.05)
    cap = 4 + 22 * ramp((an - 0.30) / 0.55)
    safety = (1 / (1 + (contrast / cap) ** 2)) / (1 + (d / 9) ** 4)
    structure = ramp((an - 0.3) / 0.5)
    safety *= 0.35 + 0.65 * np.maximum(structure, ramp((5 - contrast) / 3))
    safety *= ramp((g(weight, 6) - 0.08) / 0.36)
    confident = ramp((quality - 0.28) / 0.38)
    factor = ramp(v / 0.34) * ramp(weight / 0.24)
    tentative = 1.0 * match + 0.4 * signal
    limit = np.minimum(abs(middle) * 1.38, 7.0)
    cut = np.sign(signal) * np.minimum(limit, abs(tentative)) * ramp((middle * signal + 0.03) / 0.17)
    change = cut * factor * confident * safety * (1 + 0.22 * structure)
    return np.clip(full(change, a), -8, 8)


def combine(a, base):
    h, w = a.shape
    y, x = np.indices(a.shape, dtype="f")
    scale = np.sqrt(h * w) / 1254
    sm = g(a - 0.75 * base, 0.85 * scale)
    dx, dy = [cv2.Sobel(sm, -1, i, 1 - i, scale=scale / 8) for i in (1, 0)]
    mag = dx * dx + dy * dy

    def tensor(r):
        f = 1 / (1 + mag / 70)
        return tuple(g(f * z, r * scale) for z in (dx * dx - dy * dy, 2 * dx * dy, mag))

    X, Y, S = tensor(6)
    U, V, M = tensor(2.2)
    fine = ramp((M - 1.5) / 19)
    u = X / (S + 0.65) + 2.5 * fine * U / (M + 0.65)
    v = Y / (S + 0.65) + 2.5 * fine * V / (M + 0.65)
    confidence = np.hypot(u, v) / (1 + 2.5 * fine)
    theta = 0.5 * np.arctan2(v, u)
    tx, ty = -np.sin(theta), np.cos(theta)

    def warp(z, pair):
        return cv2.remap(z, *pair, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def coord(sign, lag):
        r = sign * lag / np.hypot(tx * 1254 / w, ty * 1254 / h)
        mid = x + tx * r * 0.5, y + ty * r * 0.5
        vx, vy = warp(tx, mid), warp(ty, mid)
        r *= np.sign(vx * tx + vy * ty) / np.maximum(0.4, np.hypot(vx, vy))
        return x + r * vx, y + r * vy

    result = 0.92 * base
    a1, b1, s1 = tensor(10)
    dominant = np.hypot(a1, b1) / (s1 + 0.04)
    plain = ramp((1.56 - s1) / 0.8)
    ordered = ramp((dominant - 0.34) / 0.39)
    keep = np.maximum(plain, ordered)
    valid = 1 / (1 + (mag / 45) ** 2)
    trust = ramp((confidence - 0.27) / 0.52)
    flat = np.maximum(plain, ramp((1.3 - g(np.minimum(mag, 15), 4 * scale)) / 0.97))
    for lag, gain in [(9, 0.56), (6, 0.54), (4, 0.57), (8, 0.51), (5, 0.50), (9, 0.42), (4, 0.39)]:
        pos, neg = coord(1, lag), coord(-1, lag)
        level = g(a - result, 0.87 * scale)
        p, m = warp(level, pos) - level, warp(level, neg) - level
        curvature = -0.5 * (p + m)
        weight = (valid * warp(valid, pos) * warp(valid, neg)) ** 0.23
        weight /= (1 + (curvature / 7) ** 4) * (1 + ((p * p + m * m) / 250) ** 2)
        normal = g(weight, 1.15 * scale)
        step = g(curvature * weight, 1.15 * scale) / np.maximum(normal, 0.12)
        step *= (0.18 + 0.82 * trust) * ramp(normal / 0.41) * valid**0.32
        residual = level - g(level, lag * 0.76 * scale)
        step = step * (1 - flat) + flat * residual / (1 + (residual / 5) ** 4)
        result += gain * step * (0.07 + 0.93 * keep)

    band = g(a, 0.75 * scale) - g(a, 2.3 * scale)
    dx, dy = [cv2.Sobel(band, -1, i, 1 - i, scale=scale / 8) for i in (1, 0)]
    mag = dx * dx + dy * dy
    x2, y2, s2 = (g(z / (1 + mag / 10), 8 * scale) for z in (dx * dx - dy * dy, 2 * dx * dy, mag))
    cross = (s2 - np.hypot(x2, y2)) * 0.5
    protect = ramp((cross - 0.52) / 0.67)
    return np.clip(result + protect * (base - result), -8, 8)


def estimate(a, weights):
    data = measure(a)
    latent = solve(data, weights)
    initial = project_correction(a, data, latent)
    return combine(a, initial)
