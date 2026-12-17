import unittest

import numpy as np
import pandas as pd

from src.diffraction.intensities.cone import geometry
from src.diffraction.intensities.partiality import correct


class ConeTests(unittest.TestCase):
    def test_partial_correction_preserves_signal_to_noise(self):
        data = pd.DataFrame(dict(counts=[-3, 5], sigma=[2, 1],
                                 offset=[0, 0.008], radius=[0.01, 0.01]))
        full = correct(data, 0.004)
        half = correct(data, 0.004, 0.5)
        np.testing.assert_allclose(half.sigma**2, data.sigma * full.sigma)
        np.testing.assert_allclose(half.counts / half.sigma, data.counts / data.sigma)
        np.testing.assert_array_equal(correct(data, 0.004, 0).counts, data.counts)
        with self.assertRaises(ValueError):
            correct(data, 0.004, 1.1)

    def test_geometry_uses_matching_orientation(self):
        pred = pd.DataFrame(dict(file=['A'], option=['A:1'], h=[0], k=[1], l=[0]))
        rotation = {f'r{i}{j}': int(i == j) for i, j in np.ndindex(3, 3)}
        options = pd.DataFrame([dict(file='A', option='A:1', **rotation)])
        result = geometry(pred, options)
        self.assertTrue(0 < result.offset.iloc[0] < result.radius.iloc[0])
        with self.assertRaises(ValueError):
            geometry(pred, options.assign(file='B'))
        with self.assertRaises(ValueError):
            geometry(pred.assign(k=0, l=1), options)
