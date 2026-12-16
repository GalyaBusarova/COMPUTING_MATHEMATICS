import math
import unittest

from integration.methods import (
    rectangles, trapezoids, simpson, gauss, tabulated_rectangles,
    tabulated_trapezoids, tabulated_simpson, richardson, runge_error, monte_carlo,
)
from integration.experiment import (
    sinc, sinc_reference, regularized, singular_cutoff, oscillatory, oscillatory_bound,
    read_table,
)


class IntegrationTest(unittest.TestCase):
    def test_newton_cotes(self):
        for method in (rectangles, trapezoids):
            self.assertAlmostEqual(method(lambda x: 2*x+3, -1, 2, 8), 12.)
        self.assertAlmostEqual(simpson(lambda x: x**3, 0, 2, 8), 4.)
        with self.assertRaises(ValueError):
            simpson(sinc, 0, 2, 3)

    def test_gauss_polynomial_exactness(self):
        # A p-point Gauss rule is exact for polynomials up to degree 2p-1.
        for p in (2, 3, 4):
            for k in range(2*p):
                self.assertAlmostEqual(gauss(lambda x: x**k, 0, 2, p), 2**(k+1)/(k+1), places=11)

    def test_table(self):
        y = read_table()
        self.assertAlmostEqual(tabulated_rectangles(y, .25), 1.609967)
        fine = tabulated_trapezoids(y, .25)
        coarse = tabulated_trapezoids(y[::2], .5)
        self.assertAlmostEqual(fine, 1.603144375)
        self.assertAlmostEqual(coarse, 1.59632175)
        self.assertAlmostEqual(richardson(fine, coarse, 2), tabulated_simpson(y, .25))
        self.assertAlmostEqual(runge_error(fine, coarse, 2), abs(fine-tabulated_simpson(y, .25)))

    def test_convergence(self):
        exact = sinc_reference()
        for method, order in ((rectangles, 2), (trapezoids, 2), (simpson, 4)):
            coarse = abs(method(sinc, 0, 2, 8)-exact)
            fine = abs(method(sinc, 0, 2, 16)-exact)
            self.assertAlmostEqual(coarse/fine, 2**order, delta=.25)

    def test_singular(self):
        self.assertLess(abs(simpson(regularized, 0, 1, 16)-math.pi/2), 1e-4)
        self.assertLess(abs(singular_cutoff(1e-10, n=4)-math.pi/2), 1e-4)

    def test_oscillatory(self):
        # Reference independently verified with scipy.integrate.quad.
        exact = 0.005699280789599
        self.assertLess(oscillatory_bound(1024), 1e-6)
        self.assertLess(abs(simpson(oscillatory, 0, 1, 1024)-exact), 1e-6)
        self.assertLess(abs(gauss(oscillatory, 0, 1, 4, 64)-exact), 1e-6)

    def test_monte_carlo(self):
        self.assertEqual(monte_carlo(lambda x: 5., 1, 3, 100), (10., 0.))
        value, se = monte_carlo(sinc, 0, 2, 100000)
        self.assertGreater(se, 0.)
        self.assertLess(abs(value-sinc_reference()), 4*se)
        self.assertEqual((value, se), monte_carlo(sinc, 0, 2, 100000))


if __name__ == "__main__":
    unittest.main()
