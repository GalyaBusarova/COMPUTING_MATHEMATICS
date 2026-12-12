"""Метод трёхдиагональной прогонки (алгоритм Томаса)."""
import numpy as np


def solve_tridiagonal(lower, diagonal, upper, rhs):
    """lower и upper имеют длину n-1, diagonal и rhs — n."""
    a, d, c, b = [np.asarray(v, dtype=float).copy()
                  for v in (lower, diagonal, upper, rhs)]
    n = len(d)
    if n == 0 or any(v.ndim != 1 for v in (a, d, c, b)):
        raise ValueError("Некорректная размерность")
    if len(a) != n - 1 or len(c) != n - 1 or len(b) != n:
        raise ValueError("Некорректные длины диагоналей")
    scale = max(np.max(np.abs(d)), np.max(np.abs(a), initial=0.0),
                np.max(np.abs(c), initial=0.0))
    threshold = np.finfo(float).eps * scale
    # Прямой ход: исключаем нижнюю диагональ.
    for i in range(1, n):
        if abs(d[i - 1]) <= threshold:
            raise ValueError("Нулевой ведущий элемент при прогонке")
        multiplier = a[i - 1] / d[i - 1]
        d[i] -= multiplier * c[i - 1]
        b[i] -= multiplier * b[i - 1]
    if abs(d[-1]) <= threshold:
        raise ValueError("Нулевой ведущий элемент при прогонке")
    # Обратный ход.
    x = np.empty(n)
    x[-1] = b[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (b[i] - c[i] * x[i + 1]) / d[i]
    return x
