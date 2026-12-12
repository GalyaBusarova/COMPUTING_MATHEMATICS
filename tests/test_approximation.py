import unittest
import numpy as np
from approximation.newton import NewtonPolynomial
from approximation.tridiagonal import solve_tridiagonal
from approximation.spline import NaturalSpline
from approximation.least_squares import LeastSquaresPolynomial


class ApproximationTest(unittest.TestCase):
    def test_newton(self):
        x = np.array([-1., 0., 2., 4.])
        y = x**3 - 2*x + 1
        p = NewtonPolynomial(x, y)
        np.testing.assert_allclose(p(x), y)
        self.assertAlmostEqual(float(p(5)), 116.)

    def test_thomas(self):
        a = np.array([1., 2.])
        d = np.array([4., 5., 6.])
        c = np.array([2., 1.])
        A = np.diag(d) + np.diag(a, -1) + np.diag(c, 1)
        expected = np.array([1., 2., 3.])
        np.testing.assert_allclose(solve_tridiagonal(a, d, c, A @ expected), expected)

    def test_spline_nodes_and_continuity(self):
        x = np.array([0., .5, 2., 3.])
        y = np.sin(x)
        s = NaturalSpline(x, y)
        np.testing.assert_allclose(s(x), y, atol=1e-13)
        h = np.diff(x)
        np.testing.assert_allclose(s.b[:-1] + 2*s.c[:-1]*h[:-1] + 3*s.d[:-1]*h[:-1]**2,
                                   s.b[1:], atol=1e-13)
        np.testing.assert_allclose(2*s.c[:-1] + 6*s.d[:-1]*h[:-1], 2*s.c[1:], atol=1e-13)
        self.assertAlmostEqual(2*s.c[0], 0.)
        self.assertAlmostEqual(2*s.c[-1] + 6*s.d[-1]*h[-1], 0.)

    def test_least_squares(self):
        x = np.linspace(-2, 3, 10)
        y = 2 + 3*x - x*x
        p = LeastSquaresPolynomial(x, y, 2)
        np.testing.assert_allclose(p(x), y, atol=1e-12)
        self.assertAlmostEqual(float(p(4)), -2.)
        noisy = y + np.sin(x)
        p = LeastSquaresPolynomial(x, noisy, 2)
        A = np.column_stack([np.ones_like(x), x, x*x])
        np.testing.assert_allclose(A.T @ (p(x) - noisy), 0, atol=1e-10)

    def test_population_forecast(self):
        x = np.arange(10.)
        y = np.array([92228496, 106021537, 123202624, 132164569, 151325798,
                      179323175, 203211926, 226545805, 248709873, 281421906]) / 1e6
        self.assertAlmostEqual(float(NewtonPolynomial(x,y)(10)), 827.906509, places=6)
        self.assertAlmostEqual(float(NaturalSpline(x,y)(10)), 314.133939, places=6)
        self.assertAlmostEqual(float(LeastSquaresPolynomial(x,y,3)(10)), 309.0209794, places=6)


if __name__ == "__main__":
    unittest.main()
