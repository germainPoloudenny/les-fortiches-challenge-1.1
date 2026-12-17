"""Explore a partiality model on the precession cone."""

import numpy as np
import pandas as pd

from src.diffraction.validation.simulation import precession, wavelength


def excitation(q):
    offset = q[:, 2] * np.cos(precession) + wavelength * (q * q).sum(axis=1) / 2
    radius = np.linalg.norm(q[:, :2], axis=1) * np.sin(precession)
    return offset, radius


def fraction(offset, radius, width):
    """Average a Gaussian profile over azimuth with width sigma in Å⁻¹."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Invalid width")
    n = max(64, int(np.ceil(5 * np.max(radius, initial=0) / width)))
    cosine = np.cos((np.arange(n) + 0.5) * np.pi / n)
    answer = np.empty(len(offset))
    for start in range(0, len(offset), 512):
        sel = slice(start, start + 512)
        z = (offset[sel, None] + radius[sel, None] * cosine) / width
        answer[sel] = np.mean(np.exp(-0.5 * z * z), axis=1)
    return answer


def correct(pred: pd.DataFrame, width: float, power: float = 1.0) -> pd.DataFrame:
    """Shrink the inverse partiality toward unity on a logarithmic scale."""
    if not 0 <= power <= 1:
        raise ValueError("Correction power must be in [0, 1]")
    p = fraction(pred.offset.to_numpy(), pred.radius.to_numpy(), width)
    if not np.all((p > 0) & (p <= 1)):
        raise ValueError("Invalid partiality")
    gain = (np.median(p) / p) ** power
    return pred.assign(counts=pred.counts * gain, sigma=pred.sigma * gain)
