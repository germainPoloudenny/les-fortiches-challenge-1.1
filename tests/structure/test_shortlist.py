"""Counts in a shortlist must remain integers when some trials fail."""

import csv
from io import StringIO
import unittest

import pandas as pd
from src.diffraction.structure.screen_score import shortlist


class Counts(unittest.TestCase):
    def check_export(self, count):
        good = dict(pipeline="variant", fold="full", mode="graph", status="ok",
                    assigned=13, work=0.41, option="wide", solution="a", n=count)
        trials = pd.DataFrame([good, dict(status="failed")])
        rows = list(csv.DictReader(StringIO(shortlist(trials).to_csv(index=False))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n"], str(count), "Non-integer reflection count")

    def test_complete(self):
        self.check_export(1358)

    def test_partition(self):
        self.check_export(1201)


if __name__ == "__main__":
    unittest.main()
