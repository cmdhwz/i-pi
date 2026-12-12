import unittest

import numpy as np

from ipi.utils.tools.heat_current import (
    aggregate,
    heat_current_acf,
    running_conductivity,
)


def direct(x, max_lag):
    return np.stack(
        [
            np.einsum("lta,ltb->lab", x[:, : x.shape[1] - k], x[:, k:])
            / (x.shape[1] - k)
            for k in range(max_lag + 1)
        ],
        axis=1,
    )


class HeatCurrentTest(unittest.TestCase):
    def test_fft_linear_full_tensor_against_direct(self):
        rng = np.random.default_rng(113)
        for n in (1, 2, 5, 6, 31, 32):
            with self.subTest(samples=n):
                x = (
                    rng.normal(size=(3, n, 3))
                    + np.array([[4, -2, 1], [-8, 2, 5], [1, 3, -6]])[:, None, :]
                )
                x[0, 0, 0] += 31
                x[0, -1, 2] -= 19
                for center in (False, True):
                    y = x - x.mean(axis=1, keepdims=True) if center else x
                    np.testing.assert_allclose(
                        heat_current_acf(x, n - 1, subtract_mean=center),
                        direct(y, n - 1),
                        rtol=1e-12,
                        atol=2e-12,
                    )

    def test_direction_and_no_wraparound(self):
        x = np.zeros((1, 7, 3))
        x[0, 0, 0] = 3
        x[0, -1, 1] = 4
        acf = heat_current_acf(x, 6)
        self.assertAlmostEqual(acf[0, 6, 0, 1], 12)
        self.assertAlmostEqual(acf[0, 6, 1, 0], 0, places=12)
        self.assertAlmostEqual(acf[0, 1, 1, 0], 0, places=12)

    def test_independent_constant_lanes_and_centering(self):
        x = np.broadcast_to(
            np.array([[1.0, 2.0, -3.0], [-2.0, 4.0, 5.0]])[:, None, :], (2, 9, 3)
        )
        expected = np.stack([np.outer(v[0], v[0]) for v in x])
        result = heat_current_acf(x, 8)
        np.testing.assert_allclose(
            result, np.broadcast_to(expected[:, None], result.shape), atol=1e-14
        )
        np.testing.assert_allclose(
            heat_current_acf(x, 8, subtract_mean=True), 0, atol=1e-14
        )

    def test_integral_units_and_lane_specific_normalization(self):
        x = np.arange(2 * 5 * 3, dtype=float).reshape(2, 5, 3) / 7 + 0.3
        acf = direct(x, 4)
        dt = 1.25
        temps, volumes = np.array([250.0, 400.0]), np.array([90.0, 125.0])
        result = running_conductivity(acf, dt, temps, volumes)
        ev, angstrom, fs, kb = 1.602176634e-19, 1e-10, 1e-15, 1.380649e-23
        expected = np.zeros_like(acf)
        for lane in range(2):
            for k in range(1, 5):
                integral = sum(
                    (acf[lane, j - 1] + acf[lane, j]) / 2 for j in range(1, k + 1)
                )
                expected[lane, k] = (
                    integral
                    * (ev * angstrom / fs) ** 2
                    * (dt * fs)
                    / (kb * temps[lane] ** 2 * volumes[lane] * angstrom**3)
                )
        np.testing.assert_allclose(result, expected, rtol=1e-14)
        np.testing.assert_allclose(
            running_conductivity(acf, dt, 250.0, 90.0)[0], expected[0]
        )

    def test_aggregate(self):
        values = np.array([[[1.0, 3.0]], [[5.0, 7.0]], [[9.0, 11.0]]])
        mean, sem = aggregate(values)
        np.testing.assert_allclose(mean, [[5.0, 7.0]])
        np.testing.assert_allclose(sem, np.std(values, axis=0, ddof=1) / np.sqrt(3))
        mean, sem = aggregate(values[:1])
        np.testing.assert_array_equal(mean, values[0])
        self.assertTrue(np.isnan(sem).all())

    def test_bad_inputs(self):
        x = np.ones((2, 4, 3))
        for value, lag in [
            (x[0], 1),
            (np.empty((0, 4, 3)), 1),
            (x, -1),
            (x, 4),
            (x, 1.5),
            (x, True),
            (x * np.nan, 1),
        ]:
            with (
                self.subTest(value=np.shape(value), lag=lag),
                self.assertRaises(ValueError),
            ):
                heat_current_acf(value, lag)
        acf = np.ones((2, 4, 3, 3))
        for a, dt, t, v in [
            (acf[0], 1, 300, 10),
            (acf, 0, 300, 10),
            (acf, [1], 300, 10),
            (acf, 1, [300], 10),
            (acf, 1, [300, 0], 10),
            (acf, 1, 300, [10, np.inf]),
        ]:
            with self.assertRaises(ValueError):
                running_conductivity(a, dt, t, v)
        for value in (np.array([]), np.array(2.0), np.array([np.nan])):
            with self.assertRaises(ValueError):
                aggregate(value)


if __name__ == "__main__":
    unittest.main()
