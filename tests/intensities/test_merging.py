from tests.archive_fixtures import archives, MEASUREMENTS
import unittest
import numpy as np
import pandas as pd
from src.diffraction.intensities.merging import (
    hybridize,
    scale_factors,
    serialmerge,
    estimate,
    inputs,
    variants,
    HKL,
)
from src.diffraction.structure.reflections import half_summary


class TestEstimators(unittest.TestCase):
    def test_scale(self):
        data = pd.DataFrame(
            dict(
                file=np.repeat(list("abc"), 40),
                h=np.tile(np.arange(40), 3),
                k=1,
                l=2,
                I=np.repeat([10.0, 20.0, 40.0], 40),
                noise=1.0,
            )
        )
        scales = scale_factors(data)
        corrected = scales.factor.to_numpy() * [10.0, 20.0, 40.0]
        self.assertLess(corrected.max() / corrected.min(), 1.15)

    def test_rank(self):
        values = np.array([5.0, 1.0, 3.0, 7.0, 6.0, 2.0, 4.0])
        ranked = serialmerge(
            np.r_[values, values * 3],
            np.repeat([0, 1], 7),
            np.tile(np.arange(7), 2),
            values * 2,
        )
        np.testing.assert_array_equal(ranked, values * 2)

    @archives(*MEASUREMENTS)
    def test_estimators(self):
        raw, swap, pred = inputs()
        obs = variants(raw, pred, swap)["prediction"]
        table, scales = estimate(obs)
        np.testing.assert_allclose(table.reference, half_summary(obs)["mean"])
        np.testing.assert_array_equal(
            np.sort(table.serialmerge), np.sort(table.average)
        )
        self.assertTrue((table.err_weighted > 0).all())
        self.assertTrue((scales.support > 0).all())
        scaled = obs.assign(I=obs.I * obs.file.map(scales.factor))
        control = scaled.groupby([*HKL, "file"]).I.mean().groupby(level=HKL)
        np.testing.assert_allclose(table.sample_median, control.median())
        np.testing.assert_allclose(table.average, control.mean())
        self.assertTrue((table.weighted >= control.min() - 1e-8).all())
        self.assertTrue((table.weighted <= control.max() + 1e-8).all())

    def test_hybrid_boundaries(self):
        data = pd.DataFrame(
            dict(
                q=[1 / 1.2, 0.9, 0.95, 1.0, 1.1],
                weighted=[9.0, 1.0, 3.0, 5.0, -2.0],
                err_weighted=[1, 2, 3, 4, 5],
                serialmerge=[8.0, 40.0, 20.0, 10.0, 60.0],
                err_serialmerge=[6, 7, 8, 9, 10],
            )
        )
        merged = hybridize(data)
        np.testing.assert_array_equal(merged.direct, [9, 40, 20, 10, 60])
        np.testing.assert_array_equal(merged.err_direct, [1, 7, 8, 9, 10])
        np.testing.assert_array_equal(merged.ranks, [9, 3, 1, -2, 5])
        np.testing.assert_array_equal(merged.err_ranks, [1, 3, 2, 5, 4])
