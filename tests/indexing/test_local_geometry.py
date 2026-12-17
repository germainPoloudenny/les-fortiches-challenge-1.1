import unittest
from pathlib import Path
import numpy as np
from src.diffraction.indexing import local_geometry as geo


class GaussianTest(unittest.TestCase):
    def test_sloping_background(self):
        y, x = np.mgrid[:25, :25]
        xy = np.array([12.31, 11.85])
        spot = (
            10
            + 0.2 * x
            - 0.1 * y
            + 150
            * np.exp(-0.5 * (((x - xy[0]) / 1.1) ** 2 + ((y - xy[1]) / 1.45) ** 2))
        )
        center, sigma, ok = geo.centroid(spot, np.array([12.0, 12.0]))
        self.assertTrue(ok)
        self.assertGreater(sigma, 0)
        np.testing.assert_allclose(center, xy, atol=1e-5)

    def test_flat_patch(self):
        xy = np.array([10.0, 10.0])
        center, sigma, ok = geo.centroid(np.ones((21, 21)), xy)
        self.assertFalse(ok)
        self.assertEqual(sigma, 1.5)
        np.testing.assert_equal(center, xy)

    def test_swap(self):
        rng = np.random.default_rng(42)
        keys = rng.integers(-6, 7, (32, 3))
        xy = (keys @ geo.basis)[:, :2]
        first = geo.scores(xy, keys, np.eye(3), 1.0, np.full(len(xy), 0.2))
        second = geo.scores(
            xy, geo.swap_axes(keys), geo.TURN, 1.0, np.full(len(xy), 0.2)
        )
        self.assertLess(first[0], first[1])
        np.testing.assert_allclose(first, second[::-1], atol=1e-6)


@unittest.skipUnless(
    Path("results/precession/geometric/choices.csv").exists()
    and Path("data/raw.zip").exists(),
    "Local frames required",
)
class OrientationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = geo.data("real")[0]
        cls.task = next(
            t for t in geo.tasks("real", raw) if t[0].startswith("1765274197560_")
        )

    def check_position(self, translation):
        name, g, info, level = self.task
        center, shift, scale, r, points = info
        keys = g[geo.HKL].to_numpy()
        expected = (keys @ geo.basis @ r)[:, :2] * scale + center + shift
        idx = geo.cKDTree(points[:, :2]).query(expected)[1]
        with geo.zipfile.ZipFile("data/raw.zip") as archive:
            image = geo.tifffile.imread(geo.io.BytesIO(archive.read("raw/" + name)))
        xy, errors, _ = zip(*(geo.centroid(image, p) for p in points[idx, :2]))
        scores = geo.scores(
            np.array(xy) + translation, keys, r, scale, np.asarray(errors)
        )
        self.assertTrue(np.all(np.isfinite(scores)))
        np.testing.assert_allclose(
            scores,
            geo.scores(np.array(xy), keys, r, scale, np.asarray(errors)),
            atol=1e-6,
        )

    def test_original(self):
        self.check_position([0, 0])

    def test_shifted(self):
        self.check_position([1, -1])


if __name__ == "__main__":
    unittest.main()
