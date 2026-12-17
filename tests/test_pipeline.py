"""Check reproducibility requirements for experiments."""

from pathlib import Path
import tempfile
import json
import unittest

import pandas as pd
from src.benchmark.evaluate import compare, read_run
from src.benchmark.metrics import digest
from src.diffraction.pipeline import export
from src.pipelines.runner import configuration


class TestPipeline(unittest.TestCase):
    def test_config(self):
        for name in ("demo", "baseline", "variant", "cone"):
            params, stages = configuration(name)
            self.assertEqual(len(stages), 5)
            self.assertEqual(params["structure"], name == "baseline")
        with self.assertRaises(ValueError):
            configuration("../baseline")

    def test_export(self):
        table = pd.DataFrame(
            dict(h=[1], k=[2], l=[3], mean=[-1.0], sigma=[2.0], size=[1])
        ).set_index(["h", "k", "l"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export(table, out)
            self.assertEqual(
                (out / "monoclinic.hkl").read_text().splitlines()[0].split(),
                ["1", "2", "3", "-1.00", "2.00"],
            )
            for bad in [table.assign(sigma=0.0), pd.concat([table, table])]:
                with self.assertRaises(ValueError):
                    export(bad, out)

    def test_incomplete_or_modified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "demo" / "a"
            d.mkdir(parents=True)
            (d.parent / "b").mkdir()
            hkl = d / "monoclinic.hkl"
            hkl.write_text("test")
            row = dict(id="a", pipeline="demo", hkl_sha256=digest(hkl), cc_half=0.6)
            (d / "metrics.json").write_text(json.dumps(row))
            self.assertEqual(read_run(root, "demo"), read_run(root, "demo/a"))
            hkl.write_text("changed")
            with self.assertRaisesRegex(ValueError, "HKL"):
                read_run(root, "demo")

    def test_archived_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "baseline" / "a"
            folder.mkdir(parents=True)
            hkl = folder / "monoclinique.hkl"
            hkl.write_text("test")
            row = dict(id="a", pipeline="baseline", hkl_sha256=digest(hkl), cc_half=0.6,
                       params=dict(indexation="pipeline:index", fusion="controle_partialite:merge"))
            path = folder / "metrics.json"
            path.write_text(json.dumps(row))
            self.assertEqual(read_run(root, "baseline")["params"],
                             dict(indexing="pipeline:index", merging="partiality_control:merge"))
            self.assertEqual(json.loads(path.read_text()), row)
            hkl.write_text("changed")
            with self.assertRaisesRegex(ValueError, "HKL"):
                read_run(root, "baseline")

    def test_incompatible(self):
        row = dict(
            synthetic=True,
            input_sha256="x",
            protocol="p",
            evaluator="e",
            trials=[1],
            selection_sha256="s",
        )
        for key in row:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare([row, {**row, key: None}])
