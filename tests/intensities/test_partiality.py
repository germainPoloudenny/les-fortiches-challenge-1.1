import unittest

import numpy as np
import pandas as pd

from src.diffraction.validation.partiality_control import corrected
from src.diffraction.validation.positive_control import KEYS, generate
from src.diffraction.intensities.partiality import fraction


class PartialityTest(unittest.TestCase):
    def test_gaussian(self):
        offsets = np.array([-0.01, 0, 0.01])
        np.testing.assert_allclose(
            fraction(offsets, np.zeros(3), 0.01), np.exp(-0.5 * (offsets / 0.01) ** 2)
        )
        with self.assertRaises(ValueError):
            fraction(offsets, np.zeros(3), 0)

    def test_quadrature(self):
        phi = np.linspace(0, 2 * np.pi, 100000, endpoint=False)
        offset = np.array([0, 0.013, -0.013, 0.02])
        expected = np.exp(
            -0.5 * ((offset[:, None] + 0.02 * np.cos(phi)) / 0.00005) ** 2
        ).mean(axis=1)
        np.testing.assert_allclose(
            fraction(offset, np.full(4, 0.02), 0.00005), expected, rtol=1e-8
        )

    def test_uniform_control(self):
        values = np.linspace(1000, 20000, len(KEYS))
        a, x, h, s = generate(10, "clean", values, 0.001)
        b, y, k, t = generate(10, "clean", values, 0.001, True)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(h, k)
        self.assertEqual(s, t)
        self.assertLess(
            abs(float(a.sum()) - float(b.sum())),
            0.01 * (float(a.sum()) - 6 * a.size - 8e5),
        )
        self.assertFalse(np.array_equal(a, b))

    def test_correction(self):
        pred = pd.DataFrame(dict(offset=[0, 0.008], radius=[0.01, 0.01], sigma=[1, 2]))
        pred["counts"] = fraction(pred.offset.values, pred.radius.values, 0.001) * 30
        result = corrected(pred, 0.001)
        np.testing.assert_allclose(result.counts, result.counts.iloc[0])
        np.testing.assert_allclose(
            result.counts / result.sigma, pred.counts / pred.sigma
        )
