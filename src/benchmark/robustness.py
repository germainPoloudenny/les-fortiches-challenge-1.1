"""Resample retained images, recompute axis choices, and solve isolated HKLs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.benchmark.hkl_check import check, trial
from src.benchmark.metrics import digest
from src.diffraction.intensities.cone import correct, merge_intensities
from src.diffraction.pipeline import axes, export

SEED = 20261215
MODES = ("chem", "standard")
CENTER = (0.001, 0.5)


def plan(files):
    files = sorted(files)
    if len(files) != 316 or len(set(files)) != 316:
        raise ValueError("Expected 316 unique images")
    rng = np.random.default_rng(SEED)
    for i in range(100):
        yield (
            f"draw{i:03}",
            sorted(rng.choice(files, 284, replace=False).tolist()),
            *CENTER,
        )
    for i, (width, power) in enumerate(
        product((0.0008, 0.001, 0.0012), (0.4, 0.5, 0.6))
    ):
        yield f"grid{i}", files, width, power


def run(job):
    source, dest, files, width, power = job
    dest.mkdir()

    def read(name):
        df = pd.read_csv(source / name, float_precision="round_trip")
        return df[df.file.isin(files)].copy()

    raw = read("indices.csv")
    pred = read("measurements.csv")
    expected = read("choices.csv").set_index("file").swap
    swap = axes(raw, pred)
    if set(swap.index) != set(files) or set(pred.file) != set(files):
        raise ValueError("Missing frames")
    swap.rename("swap").rename_axis("file").to_csv(dest / "choices.csv")
    table = merge_intensities(raw, correct(pred, width, power), swap)
    export(table, dest)
    payload = (dest / "monoclinic.hkl").read_bytes()
    if dest.name == "grid4" and payload != (source / "monoclinic.hkl").read_bytes():
        raise ValueError("Full-data control mismatch")
    stats = dict(
        reflections=check(payload),
        changed=int((swap != expected.loc[swap.index]).sum()),
    )
    for mode in MODES:
        try:
            stats[mode] = trial(dest / mode, payload, mode, 4)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            stats[mode] = dict(error=str(exc))
        (dest / "status.json").write_text(json.dumps(stats))
    return dest.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "4"
    src, out = args.source, args.output
    cases = list(plan(pd.read_csv(src / "choices.csv").file))
    out.mkdir(parents=True)
    metadata = dict(
        omp_threads=4,
        seed=SEED,
        modes=MODES,
        cases=cases,
        argv=sys.argv,
        code=digest(Path(__file__)),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        inputs={
            f: digest(src / f)
            for f in (
                "indices.csv",
                "measurements.csv",
                "choices.csv",
                "monoclinic.hkl",
                "metrics.json",
            )
        },
    )
    (out / "plan.json").write_text(json.dumps(metadata))
    jobs = [(src, out / name, files, w, b) for name, files, w, b in cases]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, jobs[100:] + jobs[:100]))


if __name__ == "__main__":
    main()
