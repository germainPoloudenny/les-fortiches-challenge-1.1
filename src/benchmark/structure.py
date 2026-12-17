"""Post-selection evaluation of aspirin candidates in the reference cell."""

from itertools import product
from pathlib import Path
import gemmi
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.benchmark.metrics import digest
from src.diffraction.structure.symmetry import distances


def sites(path: Path):
    crystal = gemmi.read_small_structure(str(path))
    heavy = [a for a in crystal.get_all_unit_cell_sites() if a.element.name != "H"]
    labels = np.array([a.element.name for a in heavy])
    xyz = np.array([list(a.fract) for a in heavy])
    if (
        sorted(labels) != sorted("C" * 36 + "O" * 16)
        or not np.isfinite(xyz).all()
        or not all(a.occ == 1 for a in heavy)
    ):
        raise ValueError(f"Expected four fully occupied C9O4 units in {path}")
    return crystal.cell, xyz, labels


def align(cell, x, labels, y, reference):
    # Enumerate equivalent monoclinic settings. Element identity must never
    # affect the assignment or break positional ties.
    best = None
    for swap in (False, True):
        z = x[:, [2, 1, 0]] if swap else x
        for sign, shift in product((1, -1), product((0, 0.5), repeat=3)):
            d = distances(z * [1, sign, 1] + shift, y, cell)
            i, j = linear_sum_assignment(d**2)
            rms = float(np.sqrt(np.mean(d[i, j] ** 2)))
            if best is None or rms < best["rmsd_A"]:
                best = dict(
                    rmsd_A=rms,
                    element_matches=int(sum(labels[i] == reference[j])),
                    max_error_A=float(d[i, j].max()),
                    swap_ac=swap,
                    sign_b=sign,
                    shift=shift,
                )
    return best


def assess(candidate: Path, reference: Path) -> dict:
    c, x, el = sites(candidate)
    rc, y, re = sites(reference)
    if not np.allclose(
        sorted(c.parameters[:3]), sorted(rc.parameters[:3]), rtol=0.03
    ) or not np.allclose(c.parameters[3:], rc.parameters[3:], atol=1):
        raise ValueError("Incompatible reference cell")
    return dict(reference_sha256=digest(reference), **align(rc, x, el, y, re))
