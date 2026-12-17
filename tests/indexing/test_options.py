from tests.archive_fixtures import archives, IMAGES
import unittest
import pandas as pd
from src.diffraction.intensities.integration import BASE, extract


@archives(*IMAGES, "results/reindexing/candidates.csv")
class TestOptions(unittest.TestCase):
    def check_frame(self, i):
        opts = (
            pd.read_csv(BASE / "orientations.csv")
            .query("rank==1 and spots>=12")
            .iloc[[i]]
            .copy()
        )
        opts["option"] = "first"
        raw = pd.read_csv(BASE / "candidates.csv")
        subset = raw[raw.file.isin(opts.file)].assign(option="first")
        expected = extract(subset)
        actual = extract(subset, options=opts)
        pd.testing.assert_frame_equal(actual.drop(columns="option"), expected)

    def test_first(self):
        self.check_frame(0)

    def test_last(self):
        self.check_frame(-1)


if __name__ == "__main__":
    unittest.main()
