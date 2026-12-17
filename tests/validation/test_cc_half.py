from tests.archive_fixtures import archives, MULTI
import unittest
import numpy as np
from scipy.stats import pearsonr
from src.diffraction.validation.cc_half import split, scores, halves, load_case, pearson


class TestHalf(unittest.TestCase):
    def test_partition(self):
        for size in (317, 491, 227):
            for trial in range(100):
                left, right = split(range(size), trial)
                self.assertEqual(sorted([*left, *right]), list(range(size)))
                self.assertLessEqual(abs(len(left) - len(right)), 1)

    def test_undefined(self):
        self.assertTrue(np.isnan(pearson([1, 1, 1], [1, 2, 3])))
        self.assertTrue(np.isnan(pearson([1, 2], [3, 4])))

    @archives(*MULTI)
    def test_independent(self):
        df, archive, minimum = load_case("multi_12")
        left, right = split(archive.index, 0)
        a, b = [
            halves(df, names, archive, minimum)["independent"]
            for names in (left, right)
        ]
        changed = halves(df[df.file.isin(left)], left, ~archive, minimum)["independent"]
        self.assertTrue(a.equals(changed))
        shared = a.index.intersection(b.index)
        expected = pearsonr(a.loc[shared, "mean"], b.loc[shared, "mean"]).statistic
        total, *shells = list(scores(a, b))
        self.assertEqual(total["common"], len(shared))
        self.assertEqual(total["common"], sum(s["common"] for s in shells))
        self.assertAlmostEqual(total["cc_half"], expected)


if __name__ == "__main__":
    unittest.main()
