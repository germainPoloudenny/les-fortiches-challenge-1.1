"""Merge candidate indexing solutions and check them with SHELXT."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.diffraction.axes.disambiguation import HKL, alternatives, solve
from src.diffraction.validation.simulation import direct, reciprocal
from src.diffraction.structure.reflections import canonical, merge, observations


def coverage(obs):
    # |h_i| <= |a_i| |q| for each direct lattice vector a_i.
    limits = np.ceil(1.15 * np.linalg.norm(direct, axis=1)).astype(int)
    grid = np.indices(2 * limits + 1).reshape(3, -1).T - limits
    keys = np.unique(canonical(grid), axis=0)
    q = np.linalg.norm(keys @ reciprocal, axis=1)
    measured = pd.MultiIndex.from_frame(pd.DataFrame(keys, columns=HKL)).isin(
        pd.MultiIndex.from_frame(obs[HKL])
    )
    result = {}
    for label, mask in [
        ("total", (q > 0) & (q < 1.15)),
        ("shell", (q > 1 / 1.2) & (q < 1)),
    ]:
        result[label + "_possible"] = int(mask.sum())
        result[label + "_observed"] = int((mask & measured).sum())
        result[label + "_pct"] = round(100 * (mask & measured).sum() / mask.sum(), 2)
    return result


def compare_reference(obs, reference):
    # Exclude frames with few spots from the reference intensities.
    ref = reference.groupby(HKL).I.median().rename("ref")
    shared = (
        obs.groupby(["file", *HKL]).I.median().reset_index().join(ref, on=HKL).dropna()
    )
    ranks = shared.groupby("file")[["I", "ref"]].rank()
    centered = ranks - ranks.groupby(shared.file).transform("mean")
    norms = (centered**2).groupby(shared.file).sum()
    dot = (centered.I * centered.ref).groupby(shared.file).sum()
    return pd.DataFrame(
        dict(
            common=shared.groupby("file").size(),
            spearman=dot / np.sqrt(norms.I * norms.ref),
        )
    )


def run_shelxt(path):
    log = path / "monoclinic.log"
    with log.open("x") as stream:
        subprocess.run(
            ["shelxt", "monoclinic", "-l2", "-t8"],
            cwd=path,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    text = log.read_text()
    if "SHELXT finished" not in text:
        raise RuntimeError(log)
    return "no_group" if "No satisfactory space group" in text else "inspect_log"


def experiment(out, source=Path("results/initial/candidates.csv")):
    raw = alternatives(pd.read_csv(source))
    counts = raw.groupby("file").size()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    jobs = []
    retained: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for label in ["12", "11", "10", "9", "8", "selection"]:
            path = out / label
            path.mkdir()
            threshold = 8 if label == "selection" else int(label)
            row = dict(config=label)
            if label == "selection":
                choices = pd.concat([retained["base"], retained["extra"]])
                df = raw[raw.file.isin(choices.index)]
            else:
                df = raw[raw.file.isin(counts[counts >= threshold].index)]
                choices, report = solve(df)
                choices["spots"] = counts
                folds = pd.DataFrame(report["held_out"])
                folds.to_csv(path / "folds.csv", index=False)
                # Normalize weighted signed agreement by the sum of absolute weights.
                row["held_out_agreement"] = report["collective"] / folds.weight.sum()
            swap = df.file.map(choices.collective_B)
            obs = observations(df, swap, min_spots=threshold)
            if label == "12":
                retained["base"], retained["reference"] = choices, obs
            if label == "8":
                extra = obs[~obs.file.isin(retained["base"].index)]
                choices = choices.join(compare_reference(extra, retained["reference"]))
                choices["retain_extra"] = (
                    (choices.spots < 12)
                    & (choices.stable_folds >= 4)
                    & (choices.common >= 4)
                    & (choices.spearman >= 0.6)
                )
                retained["extra"] = choices.loc[choices.retain_extra]
            choices.to_csv(path / "choices.csv")
            row.update(merge(df, swap, path, min_spots=threshold))
            row.update(coverage(obs))
            if row["frames"] != len(choices) or row["unique"] != row["total_observed"]:
                raise ValueError(f"Inconsistent merge for {label}")
            rows.append(row)
            jobs.append(pool.submit(run_shelxt, path))
            print(row, flush=True)
        for row, job in zip(rows, jobs):
            row["shelxt"] = job.result()
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args().output)
