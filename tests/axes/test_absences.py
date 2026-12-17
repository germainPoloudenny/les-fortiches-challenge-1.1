import unittest

import numpy as np
import pandas as pd

from src.diffraction.axes.absences import RULES, signs, measurements, discover, evidence, learn, adjust
from src.diffraction.structure.reflections import swap_axes


class AbsenceTest(unittest.TestCase):
    def test_parity_and_inversion(self):
        keys = np.array([[1, 0, 2], [2, 0, 1], [2, 0, 2], [1, 1, 2], [-1, 0, 2]])

        def table(k):
            return pd.DataFrame(k, columns=["h", "k", "l"])

        np.testing.assert_array_equal(signs(table(keys), "h0l_h"), [1, -1, 0, 0, 1])
        for r in RULES:
            np.testing.assert_array_equal(
                signs(table(keys), r), -signs(table(swap_axes(keys)), r)
            )

    def test_friedel_pair(self):
        pred = pd.DataFrame(
            dict(file="a", h=[1, -1], k=0, l=[2, -2], counts=[10, -1], sigma=1)
        )
        obs = measurements(pred)
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs.hit.iloc[0], 0.5)

    def test_detect_and_vote(self):
        files = pd.Index([f"f{i}" for i in range(25)])
        axes = pd.Series(1, index=files)
        t = pd.DataFrame(
            [
                (name, h, 0, ell, 2, y)
                for name in files
                for h, ell, y in ((1, 2, 0), (2, 1, 1))
            ],
            columns=["file", "h", "k", "l", "shell", "hit"],
        )
        rank = discover(t, axes)
        self.assertGreater(rank.set_index("rule").loc["h0l_h", "gap"], 0)
        rates = learn(t, axes, "h0l_h")
        t.loc[t.file == "f0", "hit"] = 1 - t.loc[t.file == "f0", "hit"]
        score = evidence(t, files, "h0l_h", rates)
        self.assertEqual(adjust(np.zeros(len(files)), score)[0], -1)
        self.assertTrue((score[1:] > 0).all())

    def test_no_evidence(self):
        t = pd.DataFrame(dict(file=["a"], h=1, k=0, l=1, shell=2, hit=1))
        rates = pd.DataFrame({1: [0.05], -1: [0.4]}, index=[2])
        np.testing.assert_array_equal(evidence(t, ["a", "b"], "h0l_h", rates), [0, 0])
