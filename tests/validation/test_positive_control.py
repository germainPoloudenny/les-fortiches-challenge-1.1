import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.diffraction.validation import positive_control as control


class PositiveTest(unittest.TestCase):
    def check_scale(self, value):
        table = control.ideal_table(control.crystal()).iloc[:2].copy()
        table["mean"] = [value, value / 2]
        table["sigma"] = [100, 50]
        with tempfile.TemporaryDirectory() as root, patch.object(control, "run_shelxt"):
            path = Path(root) / "solve"
            control.solve(path, table)
            data = (path / "monoclinic.hkl").read_text().splitlines()
            self.assertEqual(len(data), 3)
            for row in data[:2]:
                self.assertEqual(len(row), 28)
                self.assertAlmostEqual(
                    float(row[12:20]) / float(row[20:]), value / 100, delta=0.1
                )

    def test_strong(self):
        self.check_scale(200000)

    def test_negative(self):
        self.check_scale(-20000)

    def test_origin_and_labels(self):
        cell = control.crystal()
        found = (cell[::-1] + [0.1, 0.4, 0.7]) % 1
        result = control.match(cell, found, ["O"] * 32)
        self.assertTrue(result["geometry"])
        self.assertEqual(result["elements"], 12)
        self.assertFalse(control.match(cell, found[:-1], ["O"] * 31)["geometry"])

    def test_friedel(self):
        keys = control.UNIQUE[:30]
        cell = control.crystal()
        np.testing.assert_allclose(
            control.intensities(cell, keys), control.intensities(cell, -keys)
        )


if __name__ == "__main__":
    unittest.main()
