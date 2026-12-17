"""Re-merge the same cone measurements under the three axis assignments."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.diffraction import pipeline
from src.diffraction.intensities.cone import merge


def section(table: pd.DataFrame) -> list:
    rows = []
    for (h, k, ell), (mean, sigma, size) in table[["mean", "sigma", "size"]].iterrows():
        if k:
            continue
        if (
            not np.isfinite([mean, sigma, size]).all()
            or sigma <= 0
            or size < 1
            or size != int(size)
        ):
            raise ValueError("Invalid h0l measurement")
        rows.append([int(h), int(ell), float(mean), float(sigma), int(size)])
    if not rows:
        raise ValueError("No h0l measurements")
    return rows


def compare(path: Path, swap: pd.Series) -> dict:
    def read(name):
        return pd.read_csv(path / (name + ".csv"), float_precision="round_trip")

    raw, pred = read("indices"), read("measurements")
    files, prior, sources = pipeline.sources(raw, pred)
    data = sources["integration"]
    _, em, _ = pipeline.fit(data, files, prior)
    signs, rule, _ = pipeline.decision(
        pipeline.measurements(pred), files, prior, data, em, True
    )
    final = pd.Series(signs < 0, index=files)
    if not final.sort_index().equals(swap.sort_index()):
        raise ValueError("Axis assignments differ from the cone export")
    rms = raw.groupby("file")[["rms_A", "rms_B"]].first()
    geometry = rms.rms_B < rms.rms_A
    consensus = pd.Series(em < 0, index=files)
    merged = read("merging").set_index(["h", "k", "l"])
    if not merged.index.is_unique:
        raise ValueError("Duplicate merged reflection")
    exported = (path / "monoclinic.hkl").read_text().splitlines()[:-1]
    if len(merged) != len(exported):
        raise ValueError("Incomplete merge")
    for line, (idx, row) in zip(exported, merged.iterrows(), strict=True):
        if line != ("%4d%4d%4d%8.2f%8.2f" % (*idx, row["mean"], max(0.01, row.sigma))):
            raise ValueError("Merged intensities differ from the HKL export")
    changed = final != consensus
    names = read("frames").file
    if not names.is_unique or not final.index.isin(names).all():
        raise ValueError("Incomplete frame inventory")
    return dict(
        rejections=rejections(path, names, final.index),
        geometry=section(merge(raw, pred, geometry)),
        consensus=section(merge(raw, pred, consensus)),
        final=section(merged),
        rule=rule,
        changed=np.flatnonzero(names.isin(changed[changed].index)).tolist(),
    )


def rejections(path: Path, names: pd.Series, retained: pd.Index) -> dict:
    stats = (
        pd.read_csv(path / "multi/frames.csv")
        .set_index("file", verify_integrity=True)
        .loc[names]
    )
    counts = pd.read_csv(path / "multi/candidates.csv").groupby("file").size()
    if (
        not counts.index.isin(names).all()
        or not stats.indexed.eq(counts.reindex(names, fill_value=0)).all()
        or not stats.loc[retained].indexed.ge(12).all()
        or not stats.solutions.ge(0).all()
        or ((stats.solutions == 0) & (stats.indexed > 0)).any()
    ):
        raise ValueError("Inconsistent indexing counts")
    rejected = ~names.isin(retained).to_numpy()
    return dict(
        none=np.flatnonzero(rejected & (stats.solutions == 0)).tolist(),
        few=np.flatnonzero(
            rejected & (stats.solutions > 0) & (stats.indexed < 12)
        ).tolist(),
        refit=np.flatnonzero(rejected & (stats.indexed >= 12)).tolist(),
    )
