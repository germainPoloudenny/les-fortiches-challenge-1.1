import unittest

import numpy as np

from src.diffraction.validation.indexing_control import measure, patterns
from src.diffraction.indexing.multi_index import search
from src.diffraction.validation.simulation import calibration
from src.diffraction.structure.reflections import swap_axes


class TestMulti(unittest.TestCase):
    def test_global_swap(self):
        truth = np.array([[i, 1, 1] for i in range(2, 12)])

        def rows(keys):
            return [["x", *k, 10 - i] for i, k in enumerate(keys)]

        swapped = swap_axes(truth)
        self.assertTrue(measure(rows(swapped), truth)["success"])
        swapped[:5] = truth[:5]
        self.assertEqual(measure(rows(swapped), truth)["correct"], 5)
        self.assertFalse(measure(rows(swapped), truth)["success"])
        self.assertEqual(measure(rows(truth), np.zeros_like(truth))["correct"], 0)

    def test_joint(self):
        item, truth, _ = next(patterns(1))
        rows, options = search(item)
        self.assertTrue(measure(rows, truth)["success"])
        self.assertLessEqual(len(options), 8)
        self.assertGreater(len(options), 1)
        self.assertEqual(options[0]["spots"], len(rows))
        for record in options:
            self.assertLessEqual(
                abs(calibration / record["calibration"] - 1), 0.0100001
            )
            self.assertLessEqual(max(abs(record[k]) for k in ("dx", "dy")), 3)
            r = np.array([[record[f"r{i}{j}"] for j in range(3)] for i in range(3)])
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(r), 1)

    def test_empty(self):
        self.assertEqual(search(("empty", np.empty((0, 2)), np.empty(0))), ([], []))
