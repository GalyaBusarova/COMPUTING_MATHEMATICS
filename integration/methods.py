from math import fsum, sqrt
from random import Random


def check_n(n):
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")


def rectangles(f, a, b, n):
    """Composite midpoint rectangles, n equal subintervals."""
    check_n(n)
    h = (b - a) / n
    return h * fsum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoids(f, a, b, n):
    check_n(n)
    h = (b - a) / n
    return h * ((f(a) + f(b)) / 2 + fsum(f(a + i * h) for i in range(1, n)))


def simpson(f, a, b, n):
    """Composite Simpson rule on an even number of subintervals."""
    check_n(n)
    if n % 2:
        raise ValueError("Simpson requires even n")
    h = (b - a) / n
    odd = fsum(f(a + i * h) for i in range(1, n, 2))
    even = fsum(f(a + i * h) for i in range(2, n, 2))
    return h / 3 * (f(a) + f(b) + 4 * odd + 2 * even)


def gauss(f, a, b, points=4, n=1):
    """Gauss-Legendre quadrature with 2, 3 or 4 nodes on each panel."""
    check_n(n)
    # Nodes and weights on [-1, 1], using exact radical expressions.
    if points == 2:
        nodes = (-1 / sqrt(3), 1 / sqrt(3))
        weights = (1., 1.)
    elif points == 3:
        nodes = (-sqrt(3 / 5), 0., sqrt(3 / 5))
        weights = (5 / 9, 8 / 9, 5 / 9)
    elif points == 4:
        outer = sqrt((3 + 2 * sqrt(6 / 5)) / 7)
        inner = sqrt((3 - 2 * sqrt(6 / 5)) / 7)
        w_outer = (18 - sqrt(30)) / 36
        w_inner = (18 + sqrt(30)) / 36
        nodes = (-outer, -inner, inner, outer)
        weights = (w_outer, w_inner, w_inner, w_outer)
    else:
        raise ValueError("Gauss supports 2, 3 or 4 points")
    h = (b - a) / n
    return h / 2 * fsum(
        w * f(a + (i + 0.5) * h + h / 2 * x)
        for i in range(n) for x, w in zip(nodes, weights)
    )


def tabulated_trapezoids(y, h):
    if len(y) < 2 or h <= 0:
        raise ValueError("at least two values and positive step required")
    return h * ((y[0] + y[-1]) / 2 + fsum(y[1:-1]))


def tabulated_simpson(y, h):
    if len(y) < 3 or len(y) % 2 == 0 or h <= 0:
        raise ValueError("Simpson requires an even number of intervals and positive step")
    return h / 3 * (y[0] + y[-1] + 4 * fsum(y[1:-1:2]) + 2 * fsum(y[2:-1:2]))


def tabulated_rectangles(y, h):
    """Use odd-indexed samples as midpoints of panels of width 2h."""
    if len(y) < 3 or len(y) % 2 == 0 or h <= 0:
        raise ValueError("an even number of intervals and positive step required")
    return 2 * h * fsum(y[1:-1:2])


def richardson(fine, coarse, order):
    return fine + (fine - coarse) / (2 ** order - 1)


def runge_error(fine, coarse, order):
    return abs(fine - coarse) / (2 ** order - 1)


def monte_carlo(f, a, b, n, seed=42):
    """Uniform sampling; return the estimate and estimated standard error."""
    check_n(n)
    if n < 2:
        raise ValueError("Monte Carlo requires at least two samples")
    rng = Random(seed)
    mean, m2 = 0., 0.
    for i in range(1, n + 1):
        y = f(a + (b - a) * rng.random())
        delta = y - mean
        mean += delta / i
        m2 += delta * (y - mean)
    variance = m2 / (n - 1)
    return (b - a) * mean, abs(b - a) * sqrt(variance / n)
