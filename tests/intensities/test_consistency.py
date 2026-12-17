from tests.archive_fixtures import archives, MEASUREMENTS
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.diffraction.intensities.integration import half, export, variants
from src.diffraction.validation.cc_half import load_case, split
from src.diffraction.axes.disambiguation import axis_inputs, choose_axes


@archives(*MEASUREMENTS, "results/reindexing/thresholds/12/monoclinic.ins")
class TestMerging(unittest.TestCase):
    def compare(self, mode):
        raw, archive, _ = load_case("multi_12")
        files = split(archive.index, 0)[0]
        pred = pd.read_csv("results/integration_v2/measurements.csv")
        subset = raw[raw.file.isin(files)]
        rms, prior, data = axis_inputs(subset)
        axes, _ = choose_axes(rms, prior, data)
        obs = variants(
            subset, pred[pred.file.isin(files)], pd.Series(axes < 0, index=rms.index)
        )[mode]
        measured = half(raw, pred, files)[mode]
        with tempfile.TemporaryDirectory() as tmp:
            export(obs, Path(tmp))
            merged = pd.read_csv(Path(tmp) / "merging.csv", index_col=[0, 1, 2])
            self.assertTrue(
                np.allclose(merged["mean"], measured.loc[merged.index, "mean"]),
                "inconsistent merge",
            )

    def test_prediction(self):
        self.compare("prediction")

    def test_addition(self):
        self.compare("addition")


if __name__ == "__main__":
    unittest.main()
