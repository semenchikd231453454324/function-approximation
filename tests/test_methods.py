import unittest

import numpy as np

np.seterr(divide="ignore", over="ignore", invalid="ignore")

from approx.methods import CubicSpline, divided_differences, end_slopes, least_squares, newton_eval, tridiagonal_solve


class Newton(unittest.TestCase):
    def test_interpolates_nodes_and_reproduces_polynomial(self):
        x = np.array([0.0, 1.0, 2.5, 4.0, 5.0])
        p = lambda t: 2 - t + 0.5 * t ** 3 - 0.1 * t ** 4
        c = divided_differences(x, p(x))
        np.testing.assert_allclose(newton_eval(x, c, x), p(x), atol=1e-12)
        t = np.linspace(-1, 6, 15)
        np.testing.assert_allclose(newton_eval(x, c, t), p(t), atol=1e-10)


class Tridiagonal(unittest.TestCase):
    def test_matches_dense_solver(self):
        rng = np.random.default_rng(0)
        n = 12
        a, c = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
        b = 4 + rng.uniform(0, 1, n)
        a[0] = c[-1] = 0
        d = rng.normal(size=n)
        A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
        np.testing.assert_allclose(tridiagonal_solve(a, b, c, d), np.linalg.solve(A, d), atol=1e-12)


class Spline(unittest.TestCase):
    x = np.array([0.0, 1.0, 2.0, 3.5, 4.0, 6.0])

    def test_natural_spline_interpolates_and_is_smooth(self):
        y = np.sin(self.x)
        s = CubicSpline(self.x, y, "natural")
        np.testing.assert_allclose(s(self.x), y, atol=1e-12)
        self.assertEqual(s.M[0], 0.0)
        self.assertEqual(s.M[-1], 0.0)
        e = 1e-6
        for node in self.x[1:-1]:
            left = (s(node) - s(node - e)) / e
            right = (s(node + e) - s(node)) / e
            self.assertAlmostEqual(left, right, places=4)

    def test_clamped_spline_reproduces_cubic(self):
        p = lambda t: 1 + 2 * t - t ** 2 + 0.3 * t ** 3
        dp = lambda t: 2 - 2 * t + 0.9 * t ** 2
        s = CubicSpline(self.x, p(self.x), "clamped", (dp(self.x[0]), dp(self.x[-1])))
        t = np.linspace(-1, 7, 33)
        np.testing.assert_allclose(s(t), p(t), atol=1e-9)

    def test_end_slopes_exact_for_quadratic(self):
        x = np.arange(6.0)
        left, right = end_slopes(x, x ** 2)
        self.assertAlmostEqual(left, 0.0)
        self.assertAlmostEqual(right, 10.0)


class LeastSquares(unittest.TestCase):
    def test_matches_polyfit(self):
        rng = np.random.default_rng(1)
        x = np.linspace(0, 9, 10)
        y = 3 + 2 * x + rng.normal(size=10)
        for degree in (1, 2, 3):
            model = least_squares(x, y, degree)
            np.testing.assert_allclose(model(x), np.polyval(np.polyfit(x, y, degree), x), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
