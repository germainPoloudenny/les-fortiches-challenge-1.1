"""Keep implementation modules and test suites out of the team entry points."""
from pathlib import Path
import subprocess
import unittest


class ProjectLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        if (cls.root / ".git").exists():
            names = subprocess.check_output(["git", "ls-files"], cwd=cls.root, text=True)
            cls.files = {Path(p) for p in names.splitlines()}
        else:
            cls.files = {Path(p.name) for p in cls.root.iterdir() if p.is_file()}

    def test_source_layout(self):
        for name in ("diffraction", "benchmark", "pipelines"):
            self.assertTrue((self.root / "src" / name).is_dir())
            self.assertFalse((self.root / name).is_dir())

    def test_science_modules(self):
        misplaced = [
            p.name for p in self.files if len(p.parts) == 1 and p.suffix == ".py"
            and not p.name.startswith("test_") and p.name not in {"run.py"}
        ]
        self.assertFalse(misplaced, f"Unexpected root files: {misplaced}")

    def test_test_suites(self):
        misplaced = [
            p.name for p in self.files if len(p.parts) == 1
            and p.name.startswith("test_") and p.suffix in {".py", ".mjs", ".cjs"}
        ]
        self.assertFalse(misplaced, f"Unexpected root files: {misplaced}")

if __name__ == "__main__":
    unittest.main()
