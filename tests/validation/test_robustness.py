"""Regression cases for resampling and complete first-solution scoring."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.benchmark.robustness import plan
from src.benchmark.score_robustness import evaluate, save
from src.diffraction.structure.screen_score import model


def sample():
    xyz = np.random.default_rng(42).random((13, 3))
    lines = [
        "TITL input_a.res in P2(1)/c",
        "CELL 0.02508 11.429 6.597 11.395 90 95.75 90",
        "LATT 1",
        "SYMM -X, 1/2+Y, 1/2-Z",
        "SFAC C O H",
        "PLAN 20",
    ]
    for i, (x, y, z) in enumerate(xyz):
        symbol, index = ("C", 1) if i < 9 else ("O", 2)
        lines.append(f"{symbol}{i:03} {index} {x} {y} {z} 11.0 0.07 6")
    text = "\n".join([*lines, "HKLF 4", "END", ""])
    cell, points, elements, _, _ = model(text)
    return text, (cell, points.reshape(-1, 3), np.tile(elements, 4))


class RobustnessTest(unittest.TestCase):
    def test_draws(self):
        names = [str(i) for i in range(316)]
        trials = list(plan(names))
        self.assertEqual(trials, list(plan(reversed(names))))
        self.assertEqual(len(trials), 109)
        self.assertEqual(len({tuple(t[1]) for t in trials[:100]}), 100)
        self.assertTrue(all(len(set(t[1])) == 284 for t in trials[:100]))
        self.assertTrue(all(len(set(t[1])) == 316 for t in trials[100:]))

    def test_formula_is_insufficient(self):
        text, ref = sample()
        changed = text.replace("O009 2", "C009 1").replace("C000 1", "O000 2")
        self.assertEqual(evaluate(changed, ref)["status"], "labels")
        self.assertEqual(evaluate(changed, ref)["matches"], 44)

    def test_extra_block(self):
        text, ref = sample()
        for bad in (text + text, text + "extra", text.replace("0.07", "nan")):
            with self.assertRaises(ValueError):
                evaluate(bad, ref)

    def test_mixed_results(self):
        text, ref = sample()
        base = dict(frames=284, changed=8, reflections=1497)
        rows = [
            dict(**base, **evaluate(text, ref)),
            dict(**base, **evaluate(text.replace("P2(1)/c", "Pc"), ref)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scores"
            table = save(rows, out)
            self.assertEqual(table.status.tolist(), ["complete", "other_group"])
            self.assertEqual(str(table.matches.dtype), "Int64")
            self.assertEqual(table.matches[0], 52)
            self.assertTrue(table.matches.isna()[1])
            self.assertEqual(len((out / "rejections.csv").read_text().splitlines()), 2)
