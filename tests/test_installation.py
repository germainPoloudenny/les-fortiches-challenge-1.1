"""Check a clean copy without local data or working results."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestInstallation(unittest.TestCase):
    def clean(self, module):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(__file__).resolve().parents[1]
            for package in ("src", "tests"):
                shutil.copytree(root / package, Path(folder) / package,
                                ignore=shutil.ignore_patterns("__pycache__"))
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", module],
                cwd=folder,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("Ran 0 tests", proc.stderr)

    def test_axes(self):
        self.clean("tests.axes.test_disambiguation")

    def test_merging(self):
        self.clean("tests.intensities.test_merging")


if __name__ == "__main__":
    unittest.main()
