import unittest

import gemmi
import numpy as np

from src.diffraction.structure.scattering import predict, sfac


class TestScattering(unittest.TestCase):
    def extinction(self, h):
        cell = gemmi.UnitCell(11, 6, 11, 90, 95, 90)
        xyz = np.array([[0.124, 0.317, 0.131]])
        for u in (0.0, 0.05):
            intensities = predict(
                np.array([h, [2, 2, 2]]), cell, xyz, np.array(["C"]), u
            )
            self.assertEqual(intensities[0], 0, "inexact extinction")
            self.assertGreater(intensities[1], 0)

    def test_glide_plane(self):
        self.extinction([2, 0, 3])

    def test_screw_axis(self):
        self.extinction([0, 5, 0])

    def test_maps(self):
        for e in "CO":
            card, err = sfac(e, 0.6)
            self.assertLess(err, 1e-5)
            self.assertEqual(len(card.replace("=", "").split()), 16)
            self.assertTrue(all(len(line) < 80 for line in card.splitlines()))


if __name__ == "__main__":
    unittest.main()
