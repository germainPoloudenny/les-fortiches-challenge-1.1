import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from src.diffraction.intensities.partiality import excitation
from src.diffraction.intensities.refinement import fit, project, recover, split
from src.diffraction.structure.reflections import swap_axes


class RefinementTest(unittest.TestCase):
    def test_projection(self):
        r = Rotation.random(random_state=7).as_matrix()
        v = np.random.default_rng(42).normal(size=(20, 3))
        for rank in [3, 2]:
            v[:, rank:] = 0
            offset, radius = excitation(v @ r)
            b = recover(v, offset)
            np.testing.assert_allclose(project(v, b), (offset, radius), atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(b), 1)

    def test_families(self):
        k = np.arange(60).reshape(-1, 3)
        f = split(np.vstack([k, -k, swap_axes(k)]), np.zeros(60, int))
        np.testing.assert_array_equal(f, np.tile(f[:20], 3))

    def test_held_values_are_excluded(self):
        rng = np.random.default_rng(1)
        v = rng.uniform(-0.5, 0.5, (80, 3))
        v[:, 2] *= 0.01
        b = np.tile([0.0, 0.0, 1.0], (8, 1))
        files = np.repeat(np.arange(8), 10)
        ids = np.tile(np.arange(10), 8)
        y = rng.normal(size=80)
        train = np.arange(80) % 7 != 0

        def run(y):
            return fit(v, b, files, ids, y, 0.001, train)

        before = run(y)
        y[~train] += 10
        after = run(y)
        for i in [0, 1]:
            np.testing.assert_array_equal(before[i], after[i])
        self.assertTrue(np.all(np.linalg.norm(before[0] - b, axis=1) < 0.00301))
        np.testing.assert_allclose(after[2][~train] - before[2][~train], 10)
        np.testing.assert_array_equal(
            fit(v, b, files, ids, y, 0.001, train, False)[0], b
        )
