"""Reject ambiguous SHELXT exports before refinement."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from src.diffraction.structure.screen_score import check_training


class TrialFileTest(unittest.TestCase):
    def assert_rejected(self, count):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.hkl"
            block = "   3  -2   1    1.00    1.00\n   0   0   0    0.00    0.00\n\n_computing_structure_solution 'SHELXT'\n"
            expected = np.array([[3, -2, 1]])
            path.write_text(block)
            check_training(path, expected)
            path.write_text(block * count)
            with self.assertRaisesRegex(ValueError, "multiple HKL blocks"):
                check_training(path, expected)

    def test_three_blocks(self):
        self.assert_rejected(3)

    def test_two_blocks(self):
        self.assert_rejected(2)


if __name__ == "__main__":
    unittest.main()
