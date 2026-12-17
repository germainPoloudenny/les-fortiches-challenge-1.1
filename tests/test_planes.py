import json
from pathlib import Path
import unittest

import pandas as pd

from src.web.planes import section
from src.web.server import FILES


class PlaneTests(unittest.TestCase):
    def test_reference(self):
        data = json.loads(Path("src/web/reference.json").read_text())
        maps = data["planes"]
        rejected = maps["rejections"]
        self.assertEqual(
            {k: len(v) for k, v in rejected.items()},
            {"none": 173, "few": 174, "refit": 1},
        )
        self.assertEqual(
            sorted(sum(rejected.values(), [])),
            [i for i, f in enumerate(data["frames"]) if "swap" not in f],
        )
        self.assertEqual(maps["rule"], "h0l_h")
        self.assertEqual(len(set(maps["changed"])), 20)
        self.assertEqual(len(maps["changed"]), 20)
        self.assertIn(83, maps["changed"])
        self.assertTrue(all("swap" in data["frames"][i] for i in maps["changed"]))
        for key in ["geometry", "consensus", "final"]:
            rows = maps[key]
            self.assertEqual(len(rows), 272)
            ids = {(h, ell) for h, ell, *_ in rows}
            self.assertEqual(len(ids), len(rows))
            self.assertTrue(all((-h, -ell) not in ids for h, ell in ids))
            self.assertTrue(
                all(s > 0 and n > 0 and type(n) is int for _, _, _, s, n in rows)
            )
        hkl = [r for r in data["hkl"].splitlines()[:-1] if int(r[4:8]) == 0]
        self.assertEqual(
            hkl,
            [
                f"{h:4d}{0:4d}{ell:4d}{i:8.2f}{max(s,.01):8.2f}"
                for h, ell, i, s, _ in maps["final"]
            ],
        )

    def test_only_k_zero_preserves_negative_signal(self):
        rows = pd.DataFrame(
            dict(h=[1, 2], k=[1, 0], l=[0, -1], mean=[3, -1], sigma=[1, 2], size=[1, 3])
        ).set_index(["h", "k", "l"])
        self.assertEqual(section(rows), [[2, -1, -1.0, 2.0, 3]])
        with self.assertRaisesRegex(ValueError, "No h0l"):
            section(rows.iloc[:1])
        for bad in [0, float("nan"), -2]:
            with self.assertRaisesRegex(ValueError, "Invalid h0l"):
                section(rows.assign(sigma=bad))

    def test_view_wiring(self):
        html = Path("src/web/index.html").read_text()
        self.assertIn("planes.js", FILES)
        self.assertLess(html.index('src="planes.js"'), html.index('src="app.js"'))
        for name in (
            "patternsView",
            "planeView",
            "inspectChanges",
            "highlight",
            "hklPick",
            "sections",
            "setupdlg",
            "cifbox",
        ):
            self.assertEqual(html.count(f'id="{name}"'), 1)
