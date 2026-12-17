"""Enumerate C9O4 assignments at fixed experimental sites without bond information."""

from itertools import combinations

import gemmi
import numpy as np

from src.diffraction.structure.scattering import factor

OXYGEN = np.array(list(combinations(range(13), 4)))
MASKS = np.zeros((len(OXYGEN), 13))
np.put_along_axis(MASKS, OXYGEN, 1, axis=1)


def losses(
    cell: gemmi.UnitCell,
    points: np.ndarray,
    h: np.ndarray,
    intensities: np.ndarray,
    shells: int = 12,
) -> np.ndarray:
    """Relative squared amplitude errors after fitting one scale per shell.

    All sites share the same displacement within each shell. Its attenuation
    is absorbed in the fitted scale instead of using label-dependent U values.
    """
    if (
        points.shape != (4, 13, 3)
        or h.shape != (len(intensities), 3)
        or intensities.ndim != 1
        or not np.isfinite(points).all()
        or not np.isfinite(intensities).all()
        or not np.issubdtype(h.dtype, np.integer)
        or not 1 <= shells <= len(h)
    ):
        raise ValueError("Invalid observations or geometry")
    s2 = cell.calculate_1_d2_array(h.astype(np.int32)) / 4
    carbon, oxygen = (factor(e, s2) for e in "CO")
    waves = sum(np.cos(2 * np.pi * h @ xyz.T) for xyz in points)
    y = np.sqrt(np.maximum(intensities, 0))
    loss = np.zeros(len(MASKS))
    used = 0
    for ix in np.array_split(np.argsort(s2, kind="stable"), shells):
        obs = y[ix]
        norm = obs @ obs
        if norm <= 0:
            continue
        w = waves[ix]
        f = carbon[ix, None] * w.sum(axis=1, keepdims=True)
        calc = np.abs(f + (oxygen - carbon)[ix, None] * (w @ MASKS.T))
        den = np.einsum("ij,ij->j", calc, calc)
        if (den <= 0).any() or not np.isfinite(den).all():
            raise ValueError("Invalid calculated amplitudes")
        loss += 1 - (obs @ calc) ** 2 / (norm * den)
        used += 1
    if not used or not np.isfinite(loss).all():
        raise ValueError("No usable amplitude signal")
    return loss / used


def assign(scores: np.ndarray, initial: np.ndarray | None = None) -> np.ndarray:
    """Optionally minimize the number of changes before minimizing the loss."""
    if scores.shape != (len(OXYGEN),) or not np.isfinite(scores).all():
        raise ValueError("Invalid assignment scores")
    if initial is not None:
        if initial.shape != (13,) or not np.isin(initial, ["C", "O"]).all():
            raise ValueError("Invalid initial elements")
        edits = (MASKS != (initial == "O")).sum(axis=1)
        scores = np.where(edits == edits.min(), scores, np.inf)
    best = np.argmin(scores)
    if np.isclose(scores, scores[best], rtol=0, atol=1e-12).sum() != 1:
        raise ValueError("Ambiguous minimum")
    return np.where(MASKS[best], "O", "C")
