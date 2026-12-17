import unittest

import numpy as np
import pandas as pd

from src.diffraction.axes.em_indexing import Collective, folds, sources, iterate


class CollectiveTest(unittest.TestCase):
    def test_exclude_both_reflections(self):
        files = pd.Index(["a", "b", "c"])
        data = pd.DataFrame(
            dict(
                file=files.repeat(2),
                sign=[1, -1] * 3,
                family=0,
                log_i=[1.0, 3.0, 1.0, 0.0, 2.0, 0.0],
            )
        )
        axes = np.array([-1, 1, 1])
        for x in (0, 10):
            data.loc[0, "log_i"] = x
            a, b, ok = Collective(data, files).targets(axes)
            np.testing.assert_allclose(a[:2], [0.75, -0.75])
            np.testing.assert_allclose(b[:2], [-0.75, 0.75])
            self.assertTrue(ok.all())

    def test_support(self):
        data = pd.DataFrame(
            dict(file=["a", "b", "c"], sign=[1, 1, -1], family=0, log_i=1.0)
        )
        model = Collective(data, pd.Index(["a", "b", "c"]))
        self.assertFalse(model.targets(np.ones(3))[2].any())
        s, report = iterate(model, np.array([-1, 1, -1]), np.ones(3))
        np.testing.assert_array_equal(s, [-1, 1, -1])
        self.assertTrue(report["converged"])

    def test_shared_folds(self):
        raw = pd.DataFrame(
            dict(
                file=["x", "y"],
                h=[1, 2],
                k=1,
                l=[3, 4],
                counts=10.0,
                rms_A=1.0,
                rms_B=1.0,
            )
        )
        pred = pd.DataFrame(
            dict(
                file=["x", "y", "x"],
                h=[3, 4, 0],
                k=1,
                l=[1, 2, 1],
                counts=20.0,
                sigma=1.0,
            )
        )
        _, _, src = sources(raw, pred)
        a, b = src.values()
        self.assertEqual(set(a.family), set(b[b.family.isin(a.family)].family))
        self.assertEqual(len(set(b.family)), 3)
        for file in ("x", "y"):
            p = a[a.file == file].iloc[0]
            self.assertTrue(
                ((b.file == file) & (b.family == p.family) & (b.sign == -p.sign)).any()
            )
        parts = np.concatenate(folds(a, b))
        self.assertEqual(len(parts), len(set(parts)))
        self.assertEqual(set(parts), set(b.family))

    def test_correlation(self):
        data = pd.DataFrame(
            [
                (f, j, s, s * (j + 1) * 0.3)
                for f in "abcd"
                for j in range(5)
                for s in (-1, 1)
            ],
            columns=["file", "family", "sign", "log_i"],
        )
        model = Collective(data, pd.Index(list("abcd")))
        score, n = model.scores(np.ones(4))
        np.testing.assert_allclose(score, 2)
        np.testing.assert_array_equal(n, 10)
