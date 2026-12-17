from tests.archive_fixtures import archives, IMAGES
import unittest
import pandas as pd
import numpy as np
from src.diffraction.indexing.precession import select, HKL, swap_axes
from src.diffraction.indexing.multi_index import cone_distance, refine_joint
from src.diffraction.intensities.integration import visible
from src.diffraction.indexing.precession import BASE, refit, real_tasks, calibration
from pathlib import Path


@archives(*IMAGES)
class TestBounds(unittest.TestCase):
    def check_limit(self, idx):
        opts = pd.read_csv(BASE / "orientations.csv")
        row = (
            opts[calibration / opts.calibration > 1.01]
            .drop_duplicates("file")
            .iloc[idx]
        )
        _, tasks = real_tasks(Path("results/initial"))
        item = next(t for t in tasks if t[0] == row.file)
        options, _ = refit((item, [row.to_dict()]))
        self.assertEqual(len(options), 1)

    def test_first(self):
        self.check_limit(0)

    def test_second(self):
        self.check_limit(1)


class TestCone(unittest.TestCase):
    def test_domain(self):
        points = np.random.default_rng(42).normal(size=(500, 3)) * [90, 90, 3]
        np.testing.assert_array_equal(
            cone_distance(points) == 0, visible(points * calibration)
        )
        with self.assertRaises(ValueError):
            refine_joint(np.eye(3), points[:, :2], cone=True, scale=1.011)

    def test_comparison(self):
        opts = pd.DataFrame(
            dict(
                file=["a", "a", "b"],
                option=["a1", "a2", "b1"],
                score=[10.0, 9.99, 10.0],
                status="eligible",
            )
        )
        rows = pd.DataFrame(
            dict(
                file=list("aaaabb"),
                option=["a1", "a1", "a2", "a2", "b1", "b1"],
                h=[1, 2] * 3,
                k=0,
                l=0,
                counts=[10, 1, 1, 10, 1, 10],
            )
        )
        single = select(opts.iloc[:2], rows.iloc[:4])
        self.assertTrue((single.agreement == 0).all())
        scores = select(opts, rows)
        self.assertTrue(scores.loc["a2", "selected"])
        rows.loc[rows.file == "b", HKL] = swap_axes(
            rows.loc[rows.file == "b", HKL].to_numpy()
        )
        pd.testing.assert_frame_equal(scores, select(opts, rows))


if __name__ == "__main__":
    unittest.main()
