import unittest

import numpy as np
import pandas as pd

from src.diffraction.structure.charge_flipping import GRID, align, make_input, peaks, spectrum


class ChargeTest(unittest.TestCase):
    def test_expansion(self):
        table = pd.DataFrame(
            [[1, 2, 3, 16], [0, 2, 0, 9], [1, 0, 3, -2]],
            columns=["h", "k", "l", "mean"],
        )
        text = make_input(table, 421)
        rows = text.split("fbegin\n")[1].split("endf")[0].splitlines()
        self.assertCountEqual(
            rows,
            [
                "1 2 3 4.00000000",
                "1 -2 3 4.00000000",
                "0 2 0 3.00000000",
                "1 0 3 0.00000000",
            ],
        )
        self.assertIn("searchsymmetry no", text)

    def test_map_registration(self):
        a = np.random.default_rng(42).normal(size=GRID)
        for axes in [(0, 2), (1,), (0, 1, 2)]:
            b = np.roll(np.flip(a, axes), [7, -2, 5], axis=(0, 1, 2))
            cc, sign, shift = align(spectrum(a), spectrum(b))
            self.assertAlmostEqual(cc, 1)
            delta = peaks(a, 5) - peaks(b, 5) * sign - shift
            np.testing.assert_allclose(delta - np.rint(delta), 0, atol=1e-10)

    def test_wrap(self):
        rho = np.zeros(GRID)
        rho[0, 0, 0] = 10
        rho[-1, 0, 0] = 9
        rho[12, 12, 12] = 8
        xyz = peaks(rho, 2)
        np.testing.assert_allclose(xyz[1] * GRID, [12, 12, 12])
