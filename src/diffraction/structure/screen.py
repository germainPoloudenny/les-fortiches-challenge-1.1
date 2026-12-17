"""Screen monoclinic SHELXT solutions on merged, fixed-index data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from src.diffraction.structure.symmetry import split, HKL
from src.diffraction.structure.reflections import canonical

OPTIONS = {
    "default": [],
    "wide": ["-a0.8"],
    "chem": ["-a0.8", "-y"],
    "d1": ["-a0.8", "-d1.0"],
    "d12": ["-a0.8", "-d1.2"],
    "normalised": ["-a0.8", "-q1"],
}


def load(folder, meta):
    hkl = folder / "monoclinic.hkl"
    if sha256(hkl.read_bytes()).hexdigest() != meta["hkl_sha256"]:
        raise ValueError("HKL digest mismatch")
    lines = hkl.read_text().splitlines()
    data = pd.read_fwf(hkl, widths=[4, 4, 4, 8, 8], names=HKL + ["I", "sigma"])
    if len(data) != meta["reflections"] + 1 or data.iloc[-1].any():
        raise ValueError("Invalid reflection count or terminator")
    data = data.iloc[:-1].copy()
    data["line"] = lines[:-1]
    if (
        not np.array_equal(data[HKL], canonical(data[HKL].to_numpy()))
        or (data.sigma <= 0).any()
    ):
        raise ValueError("Expected canonical reflections with positive uncertainties")
    return data.set_index(HKL, verify_integrity=True).sort_index()


def solve(job):
    folder, option, threads = job
    cmd = ["shelxt", "trial", "-l2", f"-t{threads}", *OPTIONS[option]]
    with (folder / "trial.log").open("x") as log:
        subprocess.run(
            cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    text = (folder / "trial.log").read_text()
    if "SHELXT finished" not in text:
        raise RuntimeError(folder)
    print(folder, len(list(folder.glob("trial_*.res"))), flush=True)


def search(inputs, out, folds, workers, threads, *, metadata=None):
    if metadata is None:
        metadata = {
            src: json.loads((src / "metrics.json").read_text()) for src in inputs
        }
    data = {folder: load(folder, metadata[folder]) for folder in inputs}
    first = next(iter(data.values()))
    if any(not df.index.equals(first.index) for df in data.values()):
        raise ValueError("Different HKL sets")
    out.mkdir(parents=True)
    jobs = []
    masks = {"full": np.zeros(len(first), bool)}
    masks.update({f"fold{i}": v for i, v in enumerate(split(first)) if i < folds})
    for src, df in data.items():
        name = metadata[src]["pipeline"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(name)
        base = out / name
        base.mkdir()
        (base / "source.json").write_text(json.dumps(metadata[src], indent=2))
        ins = (src / "monoclinic.ins").read_text()
        if "LATT -1" not in ins or "SYMM" in ins:
            raise ValueError("Expected P1 input")
        for fold, held in masks.items():
            dest = base / fold
            dest.mkdir()
            df.drop(columns="line").assign(held=held).to_csv(dest / "data.csv")
            text = "\n".join(df.line[~held]) + "\n   0   0   0    0.00    0.00\n"
            for option in OPTIONS:
                folder = dest / option
                folder.mkdir()
                (folder / "trial.ins").write_text(ins)
                (folder / "trial.hkl").write_text(text)
                jobs.append((folder, option, threads))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(solve, jobs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="+", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--folds", type=int, choices=range(11), default=10)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    search(args.inputs, args.output, args.folds, args.workers, args.threads)
