import unittest

import numpy as np
import pandas as pd

from src.diffraction.indexing.second_crystal import basis, detect, overlaps, residual, rotate_groups


class SecondCrystalTest(unittest.TestCase):
    def test_primary_removed(self):
        scale = 1.006
        shift = np.array([0.3, -0.5])
        xy = (np.array([[1, 0, 0], [0, 2, 0]]) @ basis)[:, :2] * scale + shift
        mask = residual(np.vstack([xy, xy[1] + [5, 5]]), np.eye(3), shift, scale)
        np.testing.assert_array_equal(mask, [False, False, True])

    def test_control_pairs(self):
        a = np.array([[20, 30], [50, -15]], float)
        xy = np.vstack([a, -a])
        out = rotate_groups(xy, np.random.default_rng(42))
        np.testing.assert_allclose(out[:2], -out[2:])
        np.testing.assert_allclose(
            np.linalg.norm(xy, axis=1), np.linalg.norm(out, axis=1)
        )
        self.assertFalse(detect(out, np.random.default_rng(42))[0]["candidate"])

    def test_mask_is_local(self):
        pred = pd.DataFrame(
            dict(file=["a", "b", "a"], x=[7, 0, 8], y=[0, 0, 0]), index=[5, 7, 8]
        )
        spots = pd.DataFrame(dict(file=["a"], x=[0], y=[0]))
        dist = overlaps(pred, spots)
        np.testing.assert_array_equal(dist, [7, np.inf, 8])
        self.assertEqual(list(pred.index[dist <= 7]), [5])
