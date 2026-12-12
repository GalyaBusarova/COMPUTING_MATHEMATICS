"""Полиномиальный МНК: собственное QR-разложение Хаусхолдера."""
import numpy as np


class LeastSquaresPolynomial:
    def __init__(self, x, y, degree=3):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or not 0 <= degree < len(x):
            raise ValueError("Некорректные данные или степень")
        if len(np.unique(x)) <= degree:
            raise ValueError("Недостаточно различных узлов")
        # Центрируем и масштабируем аргумент, чтобы улучшить обусловленность.
        self.center = (x.max() + x.min()) / 2
        self.scale = max((x.max() - x.min()) / 2, 1.0)
        z = (x - self.center) / self.scale
        R = np.column_stack([z**k for k in range(degree + 1)])
        qy = y.copy()
        p = degree + 1
        # Отражения Хаусхолдера: одновременно преобразуем A и правую часть.
        for k in range(p):
            v = R[k:, k].copy()
            norm = np.linalg.norm(v)
            if norm <= np.finfo(float).eps:
                raise ValueError("Матрица вырождена")
            v[0] += np.copysign(norm, v[0])
            v /= np.linalg.norm(v)
            R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:])
            qy[k:] -= 2 * v * (v @ qy[k:])
        # Решаем верхнетреугольную систему R c = (Q^T y)[:p].
        self.c = np.zeros(p)
        for i in range(p - 1, -1, -1):
            self.c[i] = (qy[i] - R[i, i+1:p] @ self.c[i+1:]) / R[i, i]

    def __call__(self, t):
        z = (np.asarray(t, dtype=float) - self.center) / self.scale
        value = np.full_like(z, self.c[-1])
        for coefficient in self.c[-2::-1]:
            value = coefficient + z * value
        return value
