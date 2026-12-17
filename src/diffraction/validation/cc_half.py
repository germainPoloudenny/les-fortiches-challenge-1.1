"""Assess intensity reproducibility by splitting whole frames into two sets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.diffraction.axes.disambiguation import alternatives, axis_inputs, choose_axes
from src.diffraction.validation.simulation import seed
from src.diffraction.structure.reflections import observations, half_summary

ROOT = Path("results")
CASES = {
    "multi_12": (ROOT / "reindexing", 12),
    "multi_8": (ROOT / "reindexing", 8),
    "initial_12": (ROOT, 12),
}


def split(files, trial):
    names = np.random.default_rng([seed, trial]).permutation(sorted(files))
    return np.array_split(names, 2)


def halves(df, files, archived, minimum):
    half = df[df.file.isin(files)]
    rms, prior, data = axis_inputs(half)
    chosen, _ = choose_axes(rms, prior, data)
    result = {}
    for mode, swap in [
        ("independent", pd.Series(chosen < 0, index=rms.index)),
        ("archive", archived),
    ]:
        obs = observations(half, half.file.map(swap), min_spots=minimum)
        result[mode] = half_summary(obs)
    return result


def pearson(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def scores(a, b):
    common = a.join(b.drop(columns="q"), how="inner", rsuffix="_b")
    q = common.q.to_numpy()
    for shell, mask in [
        ("total", q > 0),
        ("d>=2", q <= 0.5),
        ("1.2<=d<2", (q > 0.5) & (q <= 1 / 1.2)),
        ("1<d<1.2", (q > 1 / 1.2) & (q < 1)),
        ("d<=1", q >= 1),
    ]:
        group = common[mask]
        x, y = group["mean"].to_numpy(), group.mean_b.to_numpy()
        # Check sensitivity to the strongest reflections.
        keep = np.argsort(x + y)[: int(0.99 * len(x))]
        yield dict(
            shell=shell,
            common=len(x),
            cc_half=pearson(x, y),
            cc_median=pearson(group["median"].to_numpy(), group.median_b.to_numpy()),
            cc_trim=pearson(x[keep], y[keep]),
        )


def load_case(case):
    base, minimum = CASES[case]
    path = base / "thresholds" / str(minimum)
    source = base if base != ROOT else ROOT / "initial"
    raw = alternatives(pd.read_csv(source / "candidates.csv"))
    df = raw[raw.groupby("file").file.transform("size") >= minimum]
    archive = pd.read_csv(path / "choices.csv").set_index("file", verify_integrity=True)
    if set(df.file) != set(archive.index) or archive.collective_B.dtype != bool:
        raise ValueError(f"Incompatible axis assignments for {case}")
    rms, prior, data = axis_inputs(df)
    chosen, _ = choose_axes(rms, prior, data)
    if not np.array_equal(chosen < 0, archive.loc[rms.index, "collective_B"]):
        raise ValueError(f"Could not reproduce axis assignments for {case}")
    return df, archive.collective_B, minimum


def batch(task):
    case, trials = task
    df, archive, minimum = load_case(case)
    rows = []
    for trial in trials:
        left, right = [
            halves(df, files, archive, minimum) for files in split(archive.index, trial)
        ]
        for mode in left:
            rows.extend(
                dict(case=case, trial=trial, mode=mode, **r)
                for r in scores(left[mode], right[mode])
            )
    return rows


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(case, range(i, i + 10)) for case in CASES for i in range(0, 100, 10)]
    with ProcessPoolExecutor(10) as pool:
        df = pd.DataFrame([row for rows in pool.map(batch, tasks) for row in rows])
    df.to_csv(out / "splits.csv", index=False)
    summary = df.groupby(["case", "mode", "shell"]).agg(
        n=("cc_half", "count"),
        common=("common", "median"),
        cc_half=("cc_half", "median"),
        p05=("cc_half", lambda s: s.quantile(0.05)),
        p95=("cc_half", lambda s: s.quantile(0.95)),
        cc_median=("cc_median", "median"),
        cc_trim=("cc_trim", "median"),
    )
    summary.to_csv(out / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
