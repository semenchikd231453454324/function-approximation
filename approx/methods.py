import numpy as np


def divided_differences(x, y):
    x = np.asarray(x, dtype=float)
    c = np.array(y, dtype=float)
    n = len(x)
    for j in range(1, n):
        c[j:] = (c[j:] - c[j - 1:-1]) / (x[j:] - x[:n - j])
    return c


def newton_eval(x, c, t):
    t = np.asarray(t, dtype=float)
    result = np.full_like(t, c[-1])
    for k in range(len(c) - 2, -1, -1):
        result = result * (t - x[k]) + c[k]
    return result


def tridiagonal_solve(a, b, c, d):
    n = len(b)
    alpha = np.zeros(n)
    beta = np.zeros(n)
    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]
    for i in range(1, n):
        denominator = b[i] + a[i] * alpha[i - 1]
        alpha[i] = -c[i] / denominator if i < n - 1 else 0.0
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denominator
    x = np.zeros(n)
    x[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]
    return x


class CubicSpline:
    def __init__(self, x, y, boundary="natural", slopes=None):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        h = np.diff(self.x)
        n = len(self.x) - 1
        a = np.zeros(n + 1)
        b = np.zeros(n + 1)
        c = np.zeros(n + 1)
        d = np.zeros(n + 1)
        for i in range(1, n):
            a[i], b[i], c[i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            d[i] = 6 * ((self.y[i + 1] - self.y[i]) / h[i] - (self.y[i] - self.y[i - 1]) / h[i - 1])
        if boundary == "natural":
            b[0] = b[n] = 1.0
        elif boundary == "clamped":
            left, right = slopes
            b[0], c[0] = 2 * h[0], h[0]
            d[0] = 6 * ((self.y[1] - self.y[0]) / h[0] - left)
            a[n], b[n] = h[n - 1], 2 * h[n - 1]
            d[n] = 6 * (right - (self.y[n] - self.y[n - 1]) / h[n - 1])
        else:
            raise ValueError(boundary)
        self.M = tridiagonal_solve(a, b, c, d)
        self.h = h

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, len(self.h) - 1)
        x0, x1, h = self.x[i], self.x[i + 1], self.h[i]
        M0, M1, y0, y1 = self.M[i], self.M[i + 1], self.y[i], self.y[i + 1]
        return (M0 * (x1 - t) ** 3 / (6 * h) + M1 * (t - x0) ** 3 / (6 * h)
                + (y0 - M0 * h * h / 6) * (x1 - t) / h + (y1 - M1 * h * h / 6) * (t - x0) / h)


def end_slopes(x, y):
    h0, h1 = x[1] - x[0], x[-1] - x[-2]
    left = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * h0)
    right = (3 * y[-1] - 4 * y[-2] + y[-3]) / (2 * h1)
    return left, right


def least_squares(x, y, degree):
    x = np.asarray(x, dtype=float)
    V = np.vander(x, degree + 1, increasing=True)
    coefficients = np.linalg.solve(V.T @ V, V.T @ np.asarray(y, dtype=float))
    return lambda t: np.vander(np.atleast_1d(np.asarray(t, dtype=float)), degree + 1, increasing=True) @ coefficients
