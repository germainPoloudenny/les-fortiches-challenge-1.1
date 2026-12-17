"""Verify the stored alignment, its associated reflection list and the browser guard."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from src.web.server import FILES


class Overlay(unittest.TestCase):
    def test_alignment(self):
        data = json.loads(Path("src/web/structure.json").read_text())
        ref = json.loads(Path("src/web/reference.json").read_text())
        self.assertEqual(
            hashlib.sha256(ref["hkl"].encode()).hexdigest(), data["sha256"]["input.hkl"]
        )
        self.assertEqual(
            data["sha256"]["input_a.res"],
            "2901caa05c205da2fba5a92a398d4f82bdf7826169ad47fe70481da146646b2d",
        )
        self.assertEqual(
            data["sha256"]["ACSALA33"],
            "279579d278f7481d96f4d9ea174073c88fefe801d0f613d2cbecf5b4daed3f4b",
        )
        points = {a["label"]: a for a in data["atoms"]}
        self.assertEqual(sorted(k[0] for k in points), list("C" * 9 + "O" * 4))
        self.assertEqual(len({tuple(sorted(pair)) for pair in data["bonds"]}), 13)
        self.assertEqual({i for pair in data["bonds"] for i in pair}, set(points))
        dist = np.array(
            [
                np.linalg.norm(np.subtract(a["solution"], a["xyz"]))
                for a in points.values()
            ]
        )
        self.assertAlmostEqual(
            float(np.sqrt(np.mean(dist**2))), 0.11604490013730129, places=10
        )
        self.assertAlmostEqual(float(dist.max()), 0.20044725017157614, places=10)
        self.assertEqual(data["alignment"]["element_matches"], 52)

    def test_static_files(self):
        html = Path("src/web/index.html").read_text()
        self.assertLess(html.index('src="structure.js"'), html.index('src="app.js"'))
        for key in ["structure.js", "structure.json"]:
            self.assertIn(key, FILES)
        for key in [
            "structure",
            "structureView",
            "overlay",
            "atomRows",
            "models",
            "resetPose",
            "atomNames",
        ]:
            self.assertEqual(html.count(f'id="{key}"'), 1)

    @unittest.skipUnless(shutil.which("node"), "Requires Node.js")
    def test_mismatch_and_switch(self):
        subprocess.run(["node", "tests/structure_guard.cjs"], check=True)
