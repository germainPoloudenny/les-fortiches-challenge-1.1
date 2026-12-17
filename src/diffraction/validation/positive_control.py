"""Run an independent positive control using kinematic electron diffraction."""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.intensities.merging import estimate, hybridize
from src.diffraction.indexing.indexing import assignments
from src.diffraction.intensities.integration import LIMIT, aperture, grid, variants, visible, write_hkl
from src.diffraction.intensities.partiality import excitation, fraction
from src.diffraction.indexing.peaks import extract
from src.diffraction.indexing.precession import COLS
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import calibration, direct, reciprocal, seed
from src.diffraction.structure.reflections import canonical, frame_means, swap_axes
from src.diffraction.validation.holdout import train

INS = """TITL Synthetic benchmark
CELL 0.02508 11.429 6.597 11.395 90 95.750 90
LATT -1
SFAC C O
UNIT 20 12
HKLF 4
END
"""
ELEMENTS = "CCCCCOOO"
KEYS = grid[np.linalg.norm(grid @ reciprocal, axis=1) < LIMIT]
UNIQUE = np.unique(canonical(KEYS), axis=0)


def expand(xyz, group):
    ops = gemmi.SpaceGroup(group).operations()
    return np.array([op.apply_to_xyz(p) for p in xyz for op in ops]) % 1


def crystal():
    rng = np.random.default_rng(seed + 82)
    sites = []
    for _ in range(5000):
        trial = sites + [rng.random(3)]
        cell = expand(trial, "P 2/m")
        delta = cell[:, None] - cell[None]
        dist = np.linalg.norm((delta - np.rint(delta)) @ direct, axis=2)
        if dist[np.triu_indices(len(cell), 1)].min() > 1.55:
            sites = trial
        if len(sites) == len(ELEMENTS):
            return cell
    raise RuntimeError("Could not construct the synthetic crystal")


def intensities(cell, keys):
    s2 = np.sum((keys @ reciprocal) ** 2, axis=1) / 4
    factors = {
        e: np.array([gemmi.Element(e).c4322.calculate_sf(x) for x in s2])
        for e in set(ELEMENTS)
    }
    weights = np.stack([factors[e] for e in ELEMENTS for _ in range(4)], axis=1)
    f = (weights * np.exp(2j * np.pi * keys @ cell.T)).sum(axis=1) * np.exp(-1.5 * s2)
    return abs(f) ** 2


def ideal_table(cell):
    values = intensities(cell, UNIQUE)
    values *= 5000 / values.max()
    return pd.DataFrame(
        dict(mean=values, sigma=np.maximum(0.05, values * 0.01), size=1),
        index=pd.MultiIndex.from_arrays(UNIQUE.T, names=HKL),
    )


def solve(path, table):
    path.mkdir()
    if (
        not np.isfinite(table[["mean", "sigma"]]).all().all()
        or (table.sigma <= 0).any()
    ):
        raise ValueError(path)
    # Both F8.2 fields must use the same scale factor.
    scale = max(
        1.0,
        table["mean"].max() / 90000,
        -table["mean"].min() / 9000,
        table.sigma.max() / 90000,
    )
    if scale > 1:
        table = table.copy()
        table[["mean", "sigma"]] = table[["mean", "sigma"]] / scale
    write_hkl(table, path, instructions=INS)
    return run_shelxt(path)


LEVELS = ("clean", "noise", "distortion", "missing")
PIXELS = np.mgrid[-5:6, -5:6].reshape(2, -1).T
STRENGTH = None


def generate(i, level, values, width=None, uniform=False):
    rng = np.random.default_rng([seed + 83, i])
    r = Rotation.random(random_state=rng).as_matrix()
    q = KEYS @ reciprocal @ r
    mask = visible(q)
    if level == "missing":
        mask &= np.random.default_rng([seed + 85, i]).random(len(q)) >= 0.35
    center = 255.5 + rng.uniform(-6, 6, 2)
    xy = q[mask, :2] / calibration
    if level in ("distortion", "missing"):
        xy = xy @ np.array([[1.004, 0.003], [0.003, 0.996]])
    xy += center
    scale = rng.uniform(0.65, 1.35)
    signal = values[mask] * scale
    if width is not None:
        p = fraction(*excitation(q[mask]), width)
        signal *= np.average(p, weights=signal) if uniform and signal.sum() else p
    strength = np.r_[signal, 8e5]
    coords = np.vstack([xy, center])
    offsets = coords[:, None, :] - np.rint(coords[:, None, :]) - PIXELS
    profile = np.exp(-(offsets**2).sum(axis=2) / (2 * 1.1**2))
    profile /= profile.sum(axis=1, keepdims=True)
    pixels = np.rint(coords).astype(int)[:, None, :] + PIXELS
    image = np.full((512, 512), 6.0, dtype=float)
    np.add.at(image, (pixels[:, :, 1], pixels[:, :, 0]), strength[:, None] * profile)
    if level != "clean":
        image = rng.poisson(image)
    return np.rint(image).astype(np.uint32), xy, KEYS[mask], scale


def blind(image, name):
    stream = io.BytesIO()
    tifffile.imwrite(stream, image)
    _, center, peaks, _ = extract((name, stream.getvalue()))
    if len(peaks) < 12:
        return len(peaks), None
    item = (name, peaks[:, :2] - center, peaks[:, 2])
    fit = train(item[1])
    if fit is None or fit[1][1].sum() < 12:
        return len(peaks), None
    _, solution, shift, scale = fit
    keys, good, _, rotation = solution
    rows = assignments(item, solution, scale)
    q = grid @ reciprocal @ rotation
    mask = visible(q)
    xy = q[mask, :2] * scale / calibration + center + shift
    counts, noise = aperture(image, xy)
    nearest = cKDTree(peaks[:, :2]).query(xy)[0]
    table = pd.DataFrame(grid[mask], columns=HKL)
    table["offset"], table["radius"] = excitation(q[mask])
    matched = pd.MultiIndex.from_frame(table).isin(
        pd.MultiIndex.from_arrays(keys[good].T)
    )
    return len(peaks), (
        rows,
        table.assign(
            file=name, counts=counts, sigma=noise, matched=matched, nearest=nearest
        ),
        peaks[good, :2],
        keys[good],
        xy,
    )


def agreement(keys, target, valid):
    def score(a):
        return max(
            np.sum(valid & (a * sign == target).all(axis=1))
            for sign in [[1, 1, 1], [-1, 1, -1], [1, -1, 1], [-1, -1, -1]]
        )

    return score(keys), score(swap_axes(keys))


def process(task):
    i, level, width, uniform = task
    name = f"sim_{i:04d}"
    image, xy, true, scale = generate(i, level, STRENGTH, width, uniform)
    n, result = blind(image, name)
    counts, sigma = aperture(image, xy)
    oracle = pd.DataFrame(canonical(true), columns=HKL).assign(
        file=name, I=counts / scale, noise=sigma / scale
    )
    stats = dict(file=name, visible=len(true), peaks=n, assigned=0)
    if result is None:
        return stats, oracle, None
    rows, pred, coords, keys, px = result
    tree = cKDTree(xy)
    dist, ix = tree.query(coords)
    a, b = agreement(keys, true[ix], dist < 2)
    stats.update(
        assigned=len(rows),
        same=a,
        swap=b,
        correct=max(a, b),
        predicted=len(pred),
        recovered=int((tree.query(px)[0] < 2).sum()),
    )
    return stats, oracle, (rows, pred)


def init(values):
    global STRENGTH
    STRENGTH = values


def render(out, levels=LEVELS, *, width=None, uniform=False):
    values = intensities(crystal(), KEYS)
    values *= 200000 / values.max()
    with ProcessPoolExecutor(16, initializer=init, initargs=(values,)) as pool:
        for level in levels:
            path = out / level
            path.mkdir()
            results = list(
                pool.map(process, [(i, level, width, uniform) for i in range(664)])
            )
            metrics, oracle, pairs = zip(*results)
            frames = pd.DataFrame(metrics)
            frames.to_csv(path / "frames.csv", index=False)
            pd.concat(oracle, ignore_index=True).to_csv(
                path / "oracle.csv", index=False
            )
            rows, pred = zip(*(p for p in pairs if p is not None))
            pd.DataFrame([r for part in rows for r in part], columns=COLS[:-1]).to_csv(
                path / "candidates.csv", index=False
            )
            pd.concat(pred, ignore_index=True).to_csv(path / "measurements.csv", index=False)
            print(
                level,
                frames.describe().loc["mean"].to_dict(),
                (frames.assigned > 0).sum(),
                flush=True,
            )


def match(cell, found, symbols):
    # The synthetic cell is centrosymmetric. Find the origin before matching.
    best = None
    for anchor in found:
        delta = found[:, None, :] + (cell[0] - anchor) - cell[None, :, :]
        delta -= np.rint(delta)
        dist = np.linalg.norm(delta @ direct, axis=2)
        i, j = linear_sum_assignment(dist)
        offset = delta[i, j].mean(axis=0)
        error = np.linalg.norm((delta[i, j] - offset) @ direct, axis=1)
        good = error <= 0.30
        score = (int(good.sum()), -float(np.mean(error**2)))
        if best is None or score > best[0]:
            chemical = np.array(symbols)[i] == np.repeat(list(ELEMENTS), 4)[j]
            best = (
                score,
                dict(
                    found=len(found),
                    matched=score[0],
                    rms=np.sqrt(-score[1]),
                    elements=int(sum(chemical & good)),
                    geometry=len(found) == len(cell) == score[0],
                ),
            )
    return best[1]


def inspect(path, cell):
    files = sorted(path.glob("monoclinic_*.res"))
    if not files:
        return dict(geometry=False, model="none")
    candidates = []
    for file in files:
        lines = file.read_text().split("HKLF")[0].splitlines()
        group = lines[0].split(" in ")[1].strip()
        sfac = next(line.split()[1:] for line in lines if line.startswith("SFAC "))
        atoms = [
            line.split()
            for line in lines
            if len(line.split()) >= 7
            and line.split()[1].isdigit()
            and line.split()[0][:1] in ("C", "O", "N", "S", "P", "B", "F", "I")
            and not line.startswith(("CELL", "SYMM", "PLAN"))
        ]
        xyz = np.array([a[2:5] for a in atoms], float)
        found = expand(xyz, group)
        symbols = np.repeat(
            [sfac[int(a[1]) - 1] for a in atoms], len(found) // len(atoms)
        )
        # Symmetry operations can coincide at a special position.
        _, ix = np.unique(found.round(5) % 1, axis=0, return_index=True)
        result = match(cell, found[ix], symbols[ix])
        candidates.append(
            dict(
                **result,
                group=group,
                model=file.name,
                r1=float(lines[2].split("R1 ")[1].split(",")[0]),
            )
        )
    return candidates[0]


def average(obs):
    measurements = frame_means(obs)
    tab = measurements.groupby(level=HKL).agg(["mean", "std", "size"])
    q = np.linalg.norm(tab.index.to_frame(index=False).values @ reciprocal, axis=1)
    fallback = tab["std"].groupby(np.floor(q * 4)).transform("median")
    tab["sigma"] = tab["std"].fillna(fallback).clip(lower=0.05) / np.sqrt(tab["size"])
    return tab


def merge_blind(path):
    raw = pd.read_csv(path / "candidates.csv")
    pred = pd.read_csv(path / "measurements.csv", float_precision="round_trip")
    rms, prior, data = axis_inputs(raw)
    axes, _ = choose_axes(rms, prior, data)
    swap = pd.Series(axes < 0, index=rms.index, name="swap")
    swap.to_csv(path / "choices.csv")
    parts = variants(raw, pred, swap)
    t = hybridize(estimate(parts["prediction"])[0])
    tables = {"peaks": average(parts["reference"])}
    for label in ["reference", "weighted", "direct"]:
        tab = t[[label, "err_" + label, "size"]].copy()
        tab.columns = ["mean", "sigma", "size"]
        tables[label] = tab
    return tables


def compare(out):
    cell = crystal()
    reference = ideal_table(cell)
    checks = [
        dict(
            level="ideal",
            stage="ideal",
            unique=len(reference),
            cc=1.0,
            **inspect(out / "ideal", cell),
        )
    ]
    frames = []
    with ThreadPoolExecutor(3) as pool:
        jobs = []
        for level in LEVELS:
            path = out / level
            tables = merge_blind(path)
            tables["oracle"] = average(pd.read_csv(path / "oracle.csv"))
            stats = pd.read_csv(path / "frames.csv").set_index("file")
            swap = pd.read_csv(path / "choices.csv").set_index("file").swap
            d = stats.loc[swap.index]
            correct = np.where(swap, d.swap, d.same)
            frames.append(
                dict(
                    level=level,
                    frames=len(stats),
                    indexed=len(d),
                    assigned=d.assigned.sum(),
                    correct_up_to_swap=d.correct.sum() / d.assigned.sum(),
                    correct_before=d.same.sum() / d.assigned.sum(),
                    correct_after=correct.sum() / d.assigned.sum(),
                    positions_matched=d.recovered.sum() / d.predicted.sum(),
                )
            )
            for label, table in tables.items():
                target = path / label
                jobs.append((level, label, table, pool.submit(solve, target, table)))
        for level, label, table, job in jobs:
            status = job.result()
            target = out / level / label
            result = inspect(target, cell)
            if status != "no_group" and result["model"] == "none":
                raise ValueError(target)
            checks.append(
                dict(
                    level=level,
                    stage=label,
                    unique=len(table),
                    cc=table["mean"].corr(reference["mean"]),
                    **result,
                )
            )
            print(checks[-1], flush=True)
    pd.DataFrame(frames).to_csv(out / "indexing.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "summary.csv", index=False)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    cell = crystal()
    np.savetxt(out / "sites.txt", cell)
    solve(out / "ideal", ideal_table(cell))
    if not inspect(out / "ideal", cell)["geometry"]:
        raise RuntimeError("The ideal geometry check failed")
    render(out)
    compare(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
