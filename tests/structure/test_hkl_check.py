"""Verify the boundary between the merged intensities and SHELXT."""

import unittest

from src.benchmark.hkl_check import INS, check


def record(h, intensity, sigma):
    return f"{h:4d}{0:4d}{0:4d}{intensity:8.2f}{sigma:8.2f}\n".encode("ascii")


class IsolationTests(unittest.TestCase):
    def test_input_has_no_structure(self):
        self.assertEqual(
            [line.split()[0] for line in INS.splitlines()],
            ["TITL", "CELL", "LATT", "SFAC", "UNIT", "HKLF", "END"],
        )
        self.assertIn("LATT -1\n", INS)
        self.assertIn("UNIT 36 16 32\n", INS)

    def test_negative_measurements_are_valid(self):
        self.assertEqual(check(record(-1, -3, 2) + record(0, 0, 0)), 1)

    def test_reject_incomplete_or_corrupt_exports(self):
        row = record(1, 3, 2)
        end = record(0, 0, 0)
        for payload in (
            row, end, row + row + end, row + end + row + end,
            row + record(0, 1, 0), row[:-2] + b"\n" + end,
            record(1, float("nan"), 1) + end,
            record(1, 3, float("inf")) + end, record(1, 3, 0) + end,
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                check(payload)
