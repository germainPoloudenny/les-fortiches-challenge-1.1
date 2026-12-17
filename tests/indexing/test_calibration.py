import unittest
import numpy as np
import pandas as pd
from src.diffraction.indexing.calibration import simulated_cases, seed, matrix, fit
from src.diffraction.indexing.multi_index import search


class TestCalibration(unittest.TestCase):
    def check_unique(self, offset):
        item, _ = next(
            (t, k)
            for t, k in simulated_cases(np.eye(2), 7, seed + 20)
            if t[0] == "noisy_006"
        )
        name, xy, counts = item
        rows, options = search((name, xy + offset, counts))
        self.assertGreaterEqual(len(rows), 8)
        self.assertEqual(len(rows), options[0]["spots"])
        self.assertEqual(len(rows), len({tuple(r[1:4]) for r in rows}), "duplicate index")

    def test_overlap(self):
        self.check_unique(0.0)

    def test_shift(self):
        self.check_unique(np.array([0.01, -0.01]))

    def test_matrix(self):
        rng = np.random.default_rng(42)
        xy = rng.normal(size=(80, 2)) * 60
        for truth in (np.eye(2), matrix([1.003, 0.004, 0.003])):
            points = xy @ np.linalg.inv(truth)
            data = pd.DataFrame(
                dict(
                    file="test",
                    x=points[:, 0],
                    y=points[:, 1],
                    target=np.linalg.norm(xy, axis=1),
                )
            )
            np.testing.assert_allclose(fit(data)["ellipse"], truth, atol=1e-8)

if __name__ == "__main__":
    unittest.main()
