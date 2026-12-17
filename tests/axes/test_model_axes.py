import unittest
import gemmi
import numpy as np
import pandas as pd
from src.diffraction.axes.model_axes import HKL, choose, family, predict, swap_axes, vote


class TestModelAxes(unittest.TestCase):
    def test_partition(self):
        h = pd.DataFrame(
            [[2, 1, -3], [-2, -1, 3], [-3, -1, 2], [3, 1, -2], [1, 1, 1]], columns=HKL
        )
        ids = family(h)
        self.assertEqual(len(set(ids[:4])), 1)
        self.assertNotEqual(ids[0], ids[-1])

    def test_conservation(self):
        base = np.array([1, -1, 1, -1, 1])
        scores = np.array([-2, 2, np.nan, 3, -3])
        np.testing.assert_array_equal(choose(base, scores), [1, -1, 1, 1, -1])

    def test_reference_frame(self):
        rng = np.random.default_rng(42)
        model = (
            gemmi.UnitCell(11.395, 6.597, 11.429, 90, 95.75, 90),
            rng.random((13, 3)),
            np.array(list("C" * 9 + "O" * 4)),
            np.full(13, 0.05),
        )
        h = rng.integers(-6, 7, (500, 3))
        df = pd.DataFrame(h, columns=HKL).assign(
            file="A", sigma=1.0, counts=predict(swap_axes(h), *model)
        )
        other = df.copy()
        other[HKL] = swap_axes(h)
        other["file"] = "B"
        result = vote(pd.concat([df, other], ignore_index=True), model)
        self.assertGreater(result.A, 2)
        self.assertAlmostEqual(result.A, -result.B)
        inverted = df.copy()
        inverted[HKL] = -h
        self.assertAlmostEqual(
            vote(pd.concat([df, inverted], ignore_index=True), model).A, result.A
        )
