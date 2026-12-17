import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from src.diffraction.structure.screen_score import (
    amplitudes,
    check_training,
    evaluate,
    orientation,
    shortlist,
)
from src.diffraction.structure.scattering import predict


class TestScreen(unittest.TestCase):
    def test_shortlist_ignores_test_scores(self):
        common = dict(
            pipeline="demo",
            fold="fold1",
            status="ok",
            mode="graph",
            assigned=13,
            option="wide",
        )
        table = pd.DataFrame(
            [
                dict(common, solution="a", work=0.4, test=0.2),
                dict(common, solution="b", work=0.3, test=0.5),
            ]
        )
        self.assertEqual(shortlist(table).solution.tolist(), ["b"])
        self.assertEqual(
            shortlist(table.assign(test=[0.8, 0.1])).solution.tolist(), ["b"]
        )

    def test_scale_excludes_held_values(self):
        held = np.array([False, True, False])
        y = np.array([4.0, 1.0, 36.0])
        calc = np.arange(1.0, 4.0)
        score, pred = evaluate(y, calc, held)
        self.assertEqual(score["work"], 0)
        self.assertEqual(score["test"], 3)
        y[1] = 100
        np.testing.assert_array_equal(evaluate(y, calc, held)[1], pred)

    def test_operator_expansion(self):
        h = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 2], [0, 2, 1]])
        cell = gemmi.UnitCell(11, 7, 10, 90, 96, 90)
        sites = np.array([[0.2, 0.3, 0.1], [0.4, 0.15, 0.46]])
        mates = sites * [1, -1, 1] + [0, 0.5, 0.5]
        points = np.stack([sites, mates, -sites, -mates])
        el = np.array(["C", "O"])
        u = np.array([0.04, 0.05])
        predicted = amplitudes(h, cell, points, el, np.ones(2), u)
        np.testing.assert_allclose(
            predicted**2, predict(h, cell, sites, el, u), atol=1e-10
        )

    def test_transformed_training_set(self):
        h = np.array([[1, 2, 3]])
        test = orientation("REM Orientation a'=c, b'=-b, c'=a", h)
        np.testing.assert_array_equal(test, [[3, -2, 1]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.hkl"
            path.write_text(
                "   3  -2   1    1.00    1.00\n   0   0   0    0.00    0.00\n"
            )
            check_training(path, test)
            with self.assertRaises(ValueError):
                check_training(path, h)
        with self.assertRaises(ValueError):
            orientation("REM Orientation unknown", h)
