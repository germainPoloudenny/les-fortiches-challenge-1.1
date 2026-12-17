import unittest

import gemmi
import numpy as np
import pandas as pd

from src.diffraction.structure.symmetry import amplitudes, identify, origins, split


class TestSymmetry(unittest.TestCase):
    cell = gemmi.UnitCell(11.395, 6.597, 11.429, 90, 95, 90)

    def test_shifted_inversion(self):
        x = np.random.default_rng(42).random((12, 3))
        x = np.vstack([x, [0.37, 0.5, 0.13] - x]) % 1
        r = np.array([1, -1, 1])
        options = origins(x, r, np.array([0, 0, 0.5]), self.cell)
        best = max(options, key=lambda a: a["score"])
        self.assertEqual(best["near"], 48)
        np.testing.assert_allclose(best["translation"], [0, 0.5, 0.5])
        self.assertEqual(identify(r, best["translation"]).number, 14)

    def test_hold_out_whole_families(self):
        index = pd.MultiIndex.from_tuples(
            [(1, 2, 3), (3, -2, 1), (-1, -2, -3), (4, 5, 6)]
        )
        masks = np.array(list(split(pd.DataFrame(index=index))))
        np.testing.assert_array_equal(masks.sum(axis=0), np.ones(4))
        np.testing.assert_array_equal(masks[:, 0], masks[:, 1])
        np.testing.assert_array_equal(masks[:, 0], masks[:, 2])
        self.assertFalse(np.any(masks[:, 0] & masks[:, 3]))

    def test_centrosymmetric_projection(self):
        x = np.array([[0.2, 0.1, 0.3], [0.3, 0.27, 0.41]])
        h = np.array([[1, 2, 3], [0, 0, 1]])
        f = amplitudes(h, self.cell, x, ["C", "O"])
        both = amplitudes(h, self.cell, np.vstack([x, -x]), ["C", "O"] * 2)
        np.testing.assert_allclose(both, 2 * f.real, atol=1e-10)
