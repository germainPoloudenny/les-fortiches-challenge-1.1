import unittest
import numpy as np
import pandas as pd

from src.diffraction.intensities.integration import aperture, visible, variants, HKL


class TestIntegration(unittest.TestCase):
    def test_signed(self):
        image = np.full((50, 50), 100, dtype=np.uint32)
        image[15, 10] = 60
        image[30, 25] = 180
        signal, sigma = aperture(
            image, np.array([[10.0, 15.0], [25.0, 30.0], [15.0, 40.0]])
        )
        np.testing.assert_array_equal(signal, [-40.0, 80.0, 0.0])
        self.assertTrue((sigma > 0).all())
        with self.assertRaises(ValueError):
            aperture(image, np.array([[1, 4]]))

    def test_cone(self):
        q = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.02], [1.0, 0.0, -0.02]])
        np.testing.assert_array_equal(visible(q), [True, False, True])

    def test_extra(self):
        raw = pd.DataFrame(dict(file="a", h=np.arange(1, 13), k=0, l=0, counts=10.0))
        pred = pd.DataFrame(
            dict(
                file="a",
                h=0,
                k=0,
                l=[1, 2, 3],
                matched=[True, False, False],
                nearest=[10.0, 7.0, 8.0],
                counts=[10.0, 20.0, -3.0],
            )
        )
        out = variants(raw, pred, pd.Series({"a": True}))
        self.assertEqual(len(out["addition"]), 13)
        self.assertEqual(out["addition"].I.iloc[-1], -30.0)
        self.assertEqual(out["addition"][HKL].iloc[-1].tolist(), [3, 0, 0])
        self.assertEqual(len(out["prediction"]), 3)
