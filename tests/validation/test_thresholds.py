from tests.archive_fixtures import archives, INITIAL
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.diffraction.structure.reflections import observations, merge
from src.diffraction.validation.thresholds import compare_reference, coverage


class TestThresholds(unittest.TestCase):
    @archives(INITIAL)
    def test_inclusion(self):
        df = pd.read_csv("results/initial/candidates.csv")
        with tempfile.TemporaryDirectory() as tmp:
            for n in range(8, 13):
                stats = merge(df, df.rms_B < df.rms_A, Path(tmp), min_spots=n)
                self.assertEqual(
                    stats["frames"], int((df.groupby("file").size() >= n).sum())
                )
                obs = observations(df, df.rms_B < df.rms_A, min_spots=n)
                self.assertEqual(coverage(obs)["total_observed"], stats["unique"])

    def test_common(self):
        def frame(name, values):
            return pd.DataFrame(dict(file=name, h=[1, 2, 3, 4, 4], k=0, l=0, I=values))

        reference = frame("ref", [1, 2, 3, 4, 4])
        extra = frame("extra", [2, 2, 3, 1, 7])
        result = compare_reference(extra, reference).loc["extra"]
        self.assertEqual(result.common, 4)
        self.assertAlmostEqual(
            result.spearman, spearmanr([1, 2, 3, 4], [2, 2, 3, 4]).statistic
        )
        flat = compare_reference(frame("flat", np.ones(5)), reference)
        self.assertTrue(np.isnan(flat.loc["flat", "spearman"]))
