"""Естественный кубический сплайн с экстраполяцией крайним полиномом."""
import numpy as np
from .tridiagonal import solve_tridiagonal


class NaturalSpline:
    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float).copy()
        y = np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.x.shape != y.shape or len(y) < 2:
            raise ValueError("Нужны как минимум два узла")
        h = np.diff(self.x)
        if np.any(h <= 0):
            raise ValueError("Узлы должны строго возрастать")
        slopes = np.diff(y) / h
        # M_i = S''(x_i). Естественные условия M_0 = M_n = 0.
        self.m = np.zeros(len(y))
        if len(y) > 2:
            off = h[1:-1]
            self.m[1:-1] = solve_tridiagonal(
                off, 2 * (h[:-1] + h[1:]), off, 6 * np.diff(slopes))
        # S_i(t) = a_i + b_i*s + c_i*s**2 + d_i*s**3, s=t-x_i.
        self.a = y[:-1].copy()
        self.b = slopes - h * (2 * self.m[:-1] + self.m[1:]) / 6
        self.c = self.m[:-1] / 2
        self.d = np.diff(self.m) / (6 * h)

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        # Вне сетки продолжаем первый / последний кубический участок.
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1,
                    0, len(self.a) - 1)
        s = t - self.x[i]
        return self.a[i] + s * (self.b[i] + s * (self.c[i] + s * self.d[i]))
