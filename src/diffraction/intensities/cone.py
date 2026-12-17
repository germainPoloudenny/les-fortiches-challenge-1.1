"""Model the fraction of a Gaussian rocking curve sampled during precession."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.diffraction.intensities.integration import extract
from src.diffraction.intensities.partiality import correct, excitation
from src.diffraction.validation.partiality_control import merge as merge_intensities
from src.diffraction.validation.simulation import reciprocal


def geometry(pred: pd.DataFrame, options: pd.DataFrame) -> pd.DataFrame:
    rows = options.set_index("option", verify_integrity=True).loc[pred.option]
    if not np.array_equal(rows.file, pred.file):
        raise ValueError("Orientation belongs to a different frame")
    rotations = rows[[f"r{i}{j}" for i, j in np.ndindex(3, 3)]].to_numpy()
    q = pred[["h", "k", "l"]].to_numpy() @ reciprocal
    offset, radius = excitation(np.einsum("ni,nij->nj", q, rotations.reshape(-1, 3, 3)))
    if not np.all(np.abs(offset) <= radius + 1e-12):
        raise ValueError("Reflection outside the precession cone")
    return pred.assign(offset=offset, radius=radius)


def integrate(archive: Path, out: Path, options: pd.DataFrame, raw: pd.DataFrame):
    pred = extract(raw, options=options, initial=out, archive_path=archive)
    return geometry(pred, options)


def merge(raw: pd.DataFrame, pred: pd.DataFrame, swap: pd.Series) -> pd.DataFrame:
    return merge_intensities(raw, correct(pred, 0.001, 0.5), swap)
