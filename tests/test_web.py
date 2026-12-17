"""Check detector coordinates and round-trip the optional browser workflow."""

from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from src.web.model import Archive, Results


class DataTests(unittest.TestCase):
    def test_duplicate_names(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("a/image.tif", b"")
                archive.writestr("b/image.tif", b"")
            with self.assertRaisesRegex(ValueError, "unique"):
                Archive(path, 2)

    def test_center_shift_applied_once(self):
        result = Results.__new__(Results)
        result.frames = pd.DataFrame(
            dict(center_x=[127.0, 260.0], center_y=[220.0, 255.0]),
            index=["indexed", "rejected"],
        )
        result.orient = pd.DataFrame(dict(dx=[0.25], dy=[-0.15]), index=["indexed"])
        for _ in range(2):
            np.testing.assert_allclose(result.center("indexed"), [127.25, 219.85])
            np.testing.assert_allclose(result.center("rejected"), [260.0, 255.0])


class BrowserTests(unittest.TestCase):
    def test_reference(self):
        import json

        root = Path("src/web")
        data = json.loads((root / "reference.json").read_text())
        self.assertEqual(len(data["frames"]), 664)
        self.assertEqual(sum("swap" in f for f in data["frames"]), 316)
        self.assertEqual(data["hkl"], Path("examples/aspirin.hkl").read_text())

    def test_launch(self):
        from unittest.mock import patch
        from src.web.server import main

        with patch("src.web.server.Server") as server, patch(
            "webbrowser.open"
        ) as launch:
            server.return_value.__enter__.return_value.origin = "http://127.0.0.1:8000"
            main([])
            launch.assert_called_once_with("http://127.0.0.1:8000/")
            main(["--no-browser"])
            launch.assert_called_once()


class CifTests(unittest.TestCase):
    SAMPLE = """data_example
_cell_length_a 10
_cell_length_b 11
_cell_length_c 12
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.1 0.2 0.3
H1 H 0 0 0
"""

    def test_reference_is_cartesian_and_excludes_hydrogen(self):
        from src.web.server import read_cif

        result = read_cif(self.SAMPLE)
        self.assertEqual(result["spacegroup"], "P 1")
        self.assertEqual(result["cell"], [10, 11, 12, 90, 90, 90])
        self.assertEqual(result["atoms"], [
            dict(label="C1", el="C", xyz=[1.0, 2.2, 3.6])
        ])

    def test_incomplete_reference(self):
        from src.web.server import read_cif

        for text in ("data_empty", self.SAMPLE.split("loop_")[0],
                     self.SAMPLE.replace("_cell_length_c 12", "")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_cif(text)
