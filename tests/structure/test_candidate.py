import unittest
import numpy as np
from src.diffraction.structure.screen_score import order_acetyl


class CandidateTest(unittest.TestCase):
    def test_terminal_oxygen_is_shorter(self):
        for first, second in [(1.2, 1.5), (1.5, 1.2)]:
            distances = np.zeros((13, 13))
            distances[10, 11:] = [first, second]
            ix = order_acetyl(np.arange(13), distances)
            self.assertEqual(distances[10, ix[11]], 1.2)
            self.assertEqual(distances[10, ix[12]], 1.5)
            np.testing.assert_array_equal(ix[:11], np.arange(11))

    def test_alignment_is_independent_of_elements(self):
        import gemmi
        from src.benchmark.structure import align

        cell = gemmi.UnitCell(11.429, 6.597, 11.395, 90, 95.75, 90)
        sites = np.array([[0.21, 0.18, 0.67], [0.39, 0.4, 0.7], [0.92, 0.1, 0.3]])
        transformed = (sites[:, [2, 1, 0]] + [0.5, 0, 0.5]) % 1
        score = align(
            cell, transformed, np.array(list("COC")), sites, np.array(list("OCC"))
        )
        self.assertAlmostEqual(score["rmsd_A"], 0)
        self.assertTrue(score["swap_ac"])
        self.assertEqual(score["element_matches"], 1)

    def test_require_solver(self):
        from src.pipelines.runner import execute

        with self.assertRaisesRegex(ValueError, "requires --solve"):
            execute("variant", 1, reference="missing.cif")
        with self.assertRaisesRegex(ValueError, "experimental"):
            execute("demo", 1, solve=True)

    def test_reference_mismatch(self):
        from src.benchmark.evaluate import compare

        row = dict(
            synthetic=False,
            input_sha256="a",
            protocol="p",
            evaluator="e",
            trials=[1],
            selection_sha256="s",
            rmsd_A=0.1,
        )
        with self.assertRaisesRegex(ValueError, "reference CIFs"):
            compare([dict(row, reference_sha256=a * 64) for a in "ab"])
