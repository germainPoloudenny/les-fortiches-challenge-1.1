import unittest

import numpy as np
import pandas as pd

from src.diffraction.axes.axis_probabilities import held_errors, mean_field, mixture


class AxesTest(unittest.TestCase):
    def test_isolated(self):
        prior = np.array([-1.0, 0.0, 1.0])
        m, _ = mean_field(np.zeros((3, 3)), prior)
        np.testing.assert_allclose(m, np.tanh(prior / 2))

    def test_fixed(self):
        w = np.array([[0.0, -2.0], [-2.0, 0.0]])
        m, _ = mean_field(w, np.zeros(2), np.array([1, 0]))
        self.assertEqual(m[0], 1)
        self.assertLess(m[1], 0)
        inverse, _ = mean_field(w, np.zeros(2), np.array([-1, 0]))
        np.testing.assert_allclose(inverse, -m)

    def test_exclude_target(self):
        files = pd.Index(["a", "b", "c"])
        training = pd.DataFrame(dict(file=files, log_i=0.0, shell=1))
        test = training.assign(family=2, sign=1, log_i=[1.0, 0.4, -0.2])
        for x in [-1, 1]:
            test.loc[0, "log_i"] = x
            rows = held_errors(training, test, files, {"pred": np.ones(3)})
            self.assertAlmostEqual(rows.pred.iloc[0], 0.1)

    def test_no_double_count(self):
        t = pd.DataFrame(dict(file=["a", "b"], h=1, k=1, l=1, I=[3.0, 3.0], noise=1.0))
        p = pd.Series([0.3, 0.8], index=["a", "b"])
        result = mixture([t, t], p, p * 0 + 1)
        self.assertEqual(result["size"].iloc[0], 2)
        self.assertAlmostEqual(result.sigma.iloc[0], 1 / np.sqrt(2))
        self.assertAlmostEqual(result["mean"].iloc[0], 3.0)
