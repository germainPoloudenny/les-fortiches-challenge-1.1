"""Compute descriptive CC½ over five splits with fixed axis assignments."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.diffraction.validation.cc_half import split, pearson
from src.diffraction.pipeline import MergeFunction

TRIALS = tuple(range(100, 105))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(
    raw: pd.DataFrame, pred: pd.DataFrame, swap: pd.Series, merge: MergeFunction, out: Path
) -> dict:
    records = []
    for trial in TRIALS:
        left, right = [
            merge(
                raw[raw.file.isin(files)], pred[pred.file.isin(files)], swap.loc[files]
            )["mean"]
            for files in split(swap.index, trial)
        ]
        common = pd.concat([left, right], axis=1, join="inner")
        cc = pearson(*common.to_numpy().T)
        if not np.isfinite(cc):
            raise ValueError(f"CC½ is undefined for split {trial}")
        records.append(dict(trial=trial, n=len(common), cc=cc))
    table = pd.DataFrame(records)
    table.to_csv(out / "splits.csv", index=False)
    return dict(
        cc_half=float(table.cc.median()),
        common=int(table.n.median()),
        trials=list(TRIALS),
    )
