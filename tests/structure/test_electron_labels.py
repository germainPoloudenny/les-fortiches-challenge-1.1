"""Check label recovery without fitting to the experimental reference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gemmi
import numpy as np
import pandas as pd

from src.benchmark.element_check import main
from src.diffraction.structure.electron_labels import MASKS, assign, losses
from src.diffraction.structure.screen_score import amplitudes


class ElementTest(unittest.TestCase):
    def setUp(self):
        self.cell = gemmi.UnitCell(11.429, 6.597, 11.395, 90, 95.75, 90)
        rng = np.random.default_rng(42)
        xyz = rng.random((13, 3))
        mate = xyz * [-1, 1, -1] + [0, 0.5, 0.5]
        self.points = np.stack([xyz, mate, -xyz, -mate])
        self.labels = np.array(list("COCCCOCCOCCOC"))
        self.h = rng.integers(-7, 8, (720, 3))
        self.obs = (
            amplitudes(
                self.h, self.cell, self.points, self.labels, np.ones(13), np.zeros(13)
            )
            ** 2
        )

    def test_exact_recovery_and_scale(self):
        self.assertEqual(MASKS.shape, (715, 13))
        for scale in [0.3, 1e3]:
            scores = losses(self.cell, self.points, self.h, self.obs * scale)
            np.testing.assert_array_equal(assign(scores), self.labels)
            self.assertAlmostEqual(scores.min(), 0)

    def test_minimum_edits(self):
        scores = losses(self.cell, self.points, self.h, self.obs)
        partial = self.labels.copy()
        partial[1] = "C"
        np.testing.assert_array_equal(assign(scores, partial), self.labels)
        partial[0] = "O"
        np.testing.assert_array_equal(assign(scores, partial), partial)
        partial[1] = "O"
        np.testing.assert_array_equal(assign(scores, partial), self.labels)

    def test_invalid_signal_and_ties(self):
        with self.assertRaises(ValueError):
            assign(np.zeros(715))
        for x in [np.zeros_like(self.obs), np.full_like(self.obs, np.nan)]:
            with self.assertRaises(ValueError):
                losses(self.cell, self.points, self.h, x)

    def test_mixed_results(self):
        def predict(folder):
            if folder.name != "draw000":
                raise ValueError("no_solution")
            return self.points, dict(direct=self.labels, limited=self.labels)

        reference = self.cell, self.points.reshape(-1, 3), np.tile(self.labels, 4)
        with TemporaryDirectory() as tmp, patch(
            "src.benchmark.element_check.predict", predict
        ), patch("src.benchmark.element_check.sites", return_value=reference), patch(
            "builtins.print"
        ):
            root = Path(tmp)
            ref = root / "test.cif"
            ref.touch()
            main(root, ref, root / "out")
            df = pd.read_csv(
                root / "out/scores.csv", dtype={"limited_matches": "Int64"}
            )
            self.assertEqual(df.limited_matches[0], 52)
            self.assertEqual(df.limited_matches.isna().sum(), 108)
            self.assertEqual(len(pd.read_csv(root / "out/rejections.csv")), 108)
