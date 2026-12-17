from tests.archive_fixtures import archives, INITIAL
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from src.diffraction.axes.disambiguation import alternatives, solve, synthetic, HKL
from src.diffraction.structure.reflections import swap_axes, merge


@archives(INITIAL)
class TestAxes(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv("results/initial/candidates.csv")
        self.frames = self.raw[self.raw.groupby("file").file.transform("size") >= 12]

    def check_stability(self, data):
        choices, _ = solve(data)
        self.assertTrue((choices.margin >= -1e-10).all(), "unstable assignment")
        isolated = choices[choices.neighbors == 0]
        self.assertTrue((isolated.geometric_B == isolated.collective_B).all())

    def test_real(self):
        self.check_stability(self.frames)

    def test_exposure(self):
        self.check_stability(self.frames.assign(counts=self.frames.counts * 2))

    @archives("results/initial/monoclinic.ins", "results/initial/monoclinic.hkl")
    def test_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            merge(self.raw, self.raw.rms_B < self.raw.rms_A, out)
            for ext in ("hkl", "ins"):
                name = "monoclinic." + ext
                self.assertEqual(
                    (out / name).read_bytes(),
                    (Path("results/initial") / name).read_bytes(),
                )

    def test_alternatives(self):
        alt = alternatives(self.raw)
        np.testing.assert_array_equal(
            swap_axes(alt[["h_B", "k_B", "l_B"]].to_numpy()), self.raw[HKL]
        )
        with self.assertRaises(ValueError):
            alternatives(self.raw.assign(counts=0))


class TestSyntheticAxes(unittest.TestCase):
    def test_known_axes(self):
        data, truth = synthetic()
        choices, _ = solve(data)
        self.assertGreater((choices.collective_B == truth).mean(), 0.9)


if __name__ == "__main__":
    unittest.main()
