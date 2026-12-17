import unittest
import numpy as np
from src.diffraction.intensities.model_angles import fit, grid, profiles


class TestModelAngles(unittest.TestCase):
    def test_rotations(self):
        offsets, turns = grid()
        np.testing.assert_array_equal(turns[0], np.eye(3))
        np.testing.assert_allclose(np.linalg.det(turns), 1)
        self.assertLessEqual(np.linalg.norm(offsets, axis=1).max(), 0.003)

    def test_simulated_tilt(self):
        offsets, turns = grid()
        h = np.array(
            [(i, j, 0) for i in range(-10, 11) for j in range(-6, 7) if i or j]
        )
        f = np.zeros(len(h), int)
        p = profiles(h, np.eye(3)[None], f, turns, 0.001)
        i = np.flatnonzero((offsets == [0.001, -0.001, 0]).all(axis=1))[0]
        intensity = np.full(len(h), 100.0)
        y = np.arcsinh(intensity * p[i])
        train = np.arange(len(h)) % 4 != 0
        idx, fixed, tilted = fit(y, intensity, f, train, p, offsets)
        self.assertLess(
            np.linalg.norm(offsets[idx[0]] - offsets[i]), np.linalg.norm(offsets[i])
        )
        exact, _, _ = fit(y, intensity, f, train, p, offsets, regularize=False)
        self.assertEqual(exact[0], i)
        self.assertLess(abs(tilted - y)[~train].mean(), abs(fixed - y)[~train].mean())

    def test_held_out(self):
        f = np.repeat([0, 1], 10)
        train = np.arange(len(f)) % 3 != 0
        offsets, _ = grid()
        rng = np.random.default_rng(42)
        p = rng.uniform(0.1, 1, (len(offsets), len(f)))
        y = rng.normal(size=len(f))

        def result():
            return fit(y, np.ones(len(f)), f, train, p, offsets)

        original = result()
        y[~train] += 30
        for a, b in zip(original, result()):
            np.testing.assert_array_equal(a, b)
