"""Полином Ньютона: разделённые разности и вложенное вычисление."""
import numpy as np


class NewtonPolynomial:
    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float).copy()
        self.c = np.asarray(y, dtype=float).copy()
        if self.x.ndim != 1 or self.x.shape != self.c.shape or len(self.x) == 0:
            raise ValueError("Нужны два одномерных массива одинаковой длины")
        if len(np.unique(self.x)) != len(self.x):
            raise ValueError("Узлы должны быть различны")
        # На каждом шаге обновляем разделённые разности порядка k.
        for k in range(1, len(self.x)):
            for i in range(len(self.x) - 1, k - 1, -1):
                self.c[i] = (self.c[i] - self.c[i - 1]) / (self.x[i] - self.x[i - k])

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        value = np.full_like(t, self.c[-1])
        for i in range(len(self.c) - 2, -1, -1):
            value = self.c[i] + (t - self.x[i]) * value
        return value
