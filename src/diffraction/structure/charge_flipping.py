"""Run charge flipping without an atomic model and check map stability."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

from src.diffraction.validation.simulation import direct, reciprocal

GRID = (48, 30, 48)
ROOT = Path("results")
CASES = {
    "ideal": ROOT / "full_positive/ideal/merging.csv",
    "sim299": ROOT / "test_partiality/intermediate/corrected_0.00055/merging.csv",
    "sim41": ROOT / "test_partiality/corrected_0.00025/merging.csv",
    "real": ROOT / "precession/selected/all/merging.csv",
    "real316": ROOT / "validation/316/all/merging.csv",
}


def make_input(table, seed, normalize=False):
    keys = table[["h", "k", "l"]].to_numpy(int)
    values = table["mean"].to_numpy(float)
    if not np.isfinite(values).all() or not (values > 0).any():
        raise ValueError("Invalid intensities")
    amp = np.sqrt(np.maximum(values, 0))
    if normalize:
        q = np.linalg.norm(keys @ reciprocal, axis=1)
        order = np.argsort(q)
        for group in np.array_split(order, 12):
            amp[group] /= np.sqrt(np.mean(amp[group] ** 2))
    # Expand the monoclinic merge, keeping one entry per Friedel pair.
    data = {}
    for (h, k, ell), a in zip(keys, amp):
        for key in [(h, k, ell), (h, -k, ell)]:
            key = max(key, tuple(-x for x in key))
            if key in data and data[key] != a:
                raise ValueError(key)
            data[key] = a
    rows = "".join(f"{h} {k} {ell} {a:.8f}\n" for (h, k, ell), a in data.items())
    return f"""title Blind charge flipping
cell 11.429 6.597 11.395 90 95.750 90
voxel {' '.join(map(str,GRID))}
outputfile density.xplor
outputformat xplor
symmetry
x1 x2 x3
endsymmetry
searchsymmetry no
randomseed {seed}
maxcycles 400
weakratio 0.2
polish yes
dataformat amplitude
fbegin
{rows}endf
"""


def solve(path, table, seed, normalize):
    path.mkdir(parents=True)
    (path / "run.inflip").write_text(make_input(table, seed, normalize))
    with (path / "stdout.txt").open("x") as stream:
        subprocess.run(
            ["superflip", "run.inflip"],
            cwd=path,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    if not (path / "density.xplor").exists():
        raise RuntimeError(path)


def density(path):
    lines = (path / "density.xplor").read_text().splitlines()
    if (
        lines[5].strip() != "ZYX"
        or lines[-2].strip() != "-9999"
        or tuple(map(int, lines[3].split()[::3])) != GRID
    ):
        raise ValueError(path)
    nx, ny, nz = GRID
    planes = np.fromstring(" ".join(lines[6:-2]), sep=" ").reshape(nz, nx * ny + 1)
    if not np.array_equal(planes[:, 0], np.arange(nz)) or not np.isfinite(planes).all():
        raise ValueError(path)
    return planes[:, 1:].reshape(nz, ny, nx).T


def peaks(rho, count):
    xyz = np.argwhere(rho == maximum_filter(rho, size=3, mode="wrap"))
    values = rho[tuple(xyz.T)]
    xyz = xyz[np.argsort(-values)[:count]]
    if len(xyz) < count:
        raise ValueError("Too few maxima")
    offsets = []
    mid = rho[tuple(xyz.T)]
    for axis in range(3):
        left, right = [np.roll(rho, i, axis=axis)[tuple(xyz.T)] for i in (1, -1)]
        denom = 2 * mid - left - right
        offsets.append(
            np.divide(
                0.5 * (right - left), denom, out=np.zeros_like(mid), where=denom > 0
            )
        )
    return ((xyz + np.array(offsets).T) / rho.shape) % 1


SEEDS = range(421, 429)


def shuffle_shells(table):
    result = table.copy()
    q = np.linalg.norm(table[["h", "k", "l"]].values @ reciprocal, axis=1)
    rng = np.random.default_rng(815)
    for indices in np.array_split(np.argsort(q), 24):
        result.loc[indices, "mean"] = rng.permutation(table.loc[indices, "mean"].values)
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    with ThreadPoolExecutor(8) as pool:
        for name, path in CASES.items():
            table = pd.read_csv(path)
            variants = {name: table}
            if name == "real316":
                variants["permutation"] = shuffle_shells(table)
                variants["real1A"] = pd.read_csv(path.parents[1] / "1A/merging.csv")
                variants["real12A"] = pd.read_csv(path.parents[1] / "1.2A/merging.csv")
            for label, data in variants.items():
                for norm in (False, True):
                    folder = out / (label + ("_norm" if norm else "_raw"))
                    for seed in SEEDS:
                        jobs.append(
                            pool.submit(solve, folder / str(seed), data, seed, norm)
                        )
        for job in jobs:
            job.result()


def spectrum(rho):
    centered = rho - rho.mean()
    return np.fft.rfftn(centered / np.linalg.norm(centered))


def align(a, b):
    mirror = b[:, (-np.arange(b.shape[1])) % b.shape[1], :]
    best = None
    for other, sign in [
        (b, [1, 1, 1]),
        (mirror, [1, -1, 1]),
        (b.conj(), [-1, -1, -1]),
        (mirror.conj(), [-1, 1, -1]),
    ]:
        grid = np.fft.irfftn(a * other.conj(), s=GRID)
        idx = np.unravel_index(grid.argmax(), GRID)
        if best is None or grid[idx] > best[0]:
            best = (float(grid[idx]), np.array(sign), np.array(idx) / GRID)
    return best


def agreement(a, b):
    return align(a, b)[0]


def recurrence(out):
    pairs = pd.read_csv(out / "maps.csv")
    rows = []
    for case, group in pairs.groupby("case"):
        scores = (
            group.groupby("i").cc.sum().add(group.groupby("j").cc.sum(), fill_value=0)
        )
        ref = int(scores.idxmax())
        n = 32 if case.startswith(("sim", "ideal")) else 52
        rho = density(out / case / str(ref))
        a = spectrum(rho)
        xyz = peaks(rho, n)
        hits = np.ones(n, int)
        for seed in SEEDS:
            if seed == ref:
                continue
            rho = density(out / case / str(seed))
            cc, sign, shift = align(a, spectrum(rho))
            saved = group[
                ((group.i == ref) & (group.j == seed))
                | ((group.j == ref) & (group.i == seed))
            ].cc.item()
            if abs(cc - saved) > 1e-7:
                raise ValueError(case)
            points = peaks(rho, n) * sign + shift
            delta = xyz[:, None] - points[None]
            dist = np.linalg.norm((delta - np.rint(delta)) @ direct, axis=2)
            i, j = linear_sum_assignment((dist > 0.30) * 1000 + dist)
            hits[i] += dist[i, j] <= 0.30
        rows.append(
            dict(
                case=case,
                reference=ref,
                peaks=n,
                all8=int(sum(hits == 8)),
                at_least6=int(sum(hits >= 6)),
                median=float(np.median(hits)),
            )
        )
    pd.DataFrame(rows).to_csv(out / "recurrence.csv", mode="x", index=False)


def report(out):
    import re

    from src.diffraction.validation.positive_control import crystal, match

    rows = []
    pairs = []
    summary = []
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        label = folder.name
        synthetic = label.startswith(("sim", "ideal"))
        maps = {}
        for seed in SEEDS:
            path = folder / str(seed)
            log = (path / "run.sflog").read_text()
            if (
                "Electron density written to file density.xplor" not in log
                or "End of the calculation" not in log
            ):
                raise RuntimeError(path)
            converged = "Calculation successfully converged" in log
            if not converged and "No convergence was detected" not in log:
                raise ValueError(path)
            rho = density(path)
            maps[seed] = spectrum(rho)
            row = dict(
                case=label,
                seed=seed,
                converged=converged,
                r_final=float(re.findall(r"R:\s+([0-9.]+)", log)[-1]),
            )
            if synthetic:
                res = match(crystal(), peaks(rho, 32), ["X"] * 32)
                row.update(
                    matched=res["matched"], rms=res["rms"], geometry=res["geometry"]
                )
            rows.append(row)
        for i in SEEDS:
            for j in SEEDS:
                if i < j:
                    pairs.append(
                        dict(case=label, i=i, j=j, cc=agreement(maps[i], maps[j]))
                    )
        values = [p["cc"] for p in pairs if p["case"] == label]
        runs = pd.DataFrame(rows[-len(SEEDS) :])
        summary.append(
            dict(
                case=label,
                n=len(runs),
                converged=runs.converged.sum(),
                geometry=runs.geometry.sum() if synthetic else None,
                matched_max=runs.matched.max() if synthetic else None,
                cc_median=np.median(values),
                cc_max=max(values),
                r_median=runs.r_final.median(),
            )
        )
    for name, data in [("runs", rows), ("maps", pairs), ("summary", summary)]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    run(out)
    report(out)
    recurrence(out)
