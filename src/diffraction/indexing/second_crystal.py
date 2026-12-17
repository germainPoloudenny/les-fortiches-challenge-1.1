"""Search for a second lattice among residual peaks in retained frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from src.diffraction.intensities.merging import CUTS
from src.diffraction.indexing.indexing import assess, basis
from src.diffraction.intensities.integration import grid, visible, write_hkl
from src.diffraction.indexing.multi_index import cone_distance, real_tasks
from src.diffraction.indexing.precession import evaluate as evaluate_merge
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import calibration, seed
from src.diffraction.validation.holdout import groups, partition, train

SOURCE = Path("results/precession")
COLS = [f"r{i}{j}" for i, j in np.ndindex(3, 3)]


def residual(xy, r, shift, scale):
    _, _, primary = assess(r[None], (xy - shift) / scale)
    return ~primary[0]


def rotate_groups(xy, rng):
    labels = groups(xy)
    theta = rng.uniform(-np.pi, np.pi, labels.max() + 1)[labels]
    c, s = np.cos(theta), np.sin(theta)
    return xy * c[:, None] + xy[:, ::-1] * np.array([-1, 1]) * s[:, None]


def supported(xy, fit):
    _, (_, _, _, r), shift, scale = fit
    _, keys, good = assess(r[None], (xy - shift) / scale)
    pred = keys[0] @ basis @ r
    err = np.linalg.norm(pred[:, :2] * scale + shift - xy, axis=1)
    return (
        good[0]
        & (err < 1.6)
        & (abs(cone_distance(pred)) < 1.3)
        & np.any(keys[0] != 0, axis=1)
    )


def detect(xy, rng):
    out = dict(secondary=0, groups=0, confirmed=0, best_held=0, candidate=False)
    if len(xy) < 12:
        return out, None
    fit = train(xy)
    if fit is None:
        return out, None
    _, (_, good, _, r), shift, scale = fit
    good = good & supported(xy, fit)
    labels = groups(xy)
    num = len(np.unique(labels[good]))
    out.update(secondary=int(good.sum()), groups=num)
    if good.sum() < 12 or num < 7:
        return out, None
    for _ in range(5):
        held = partition(labels, rng)
        trial = train(xy[~held])
        if trial is None:
            continue
        hits = supported(xy, trial) & good
        if hits[~held].sum() < 8:
            continue
        n = len(np.unique(labels[held & hits]))
        out["best_held"] = max(n, out["best_held"])
        out["confirmed"] += int(n >= 3)
    out.update(
        candidate=out["confirmed"] >= 2,
        dx=shift[0],
        dy=shift[1],
        scale=scale,
        **dict(zip(COLS, r.ravel())),
    )
    return out, good


def evaluate(task):
    idx, name, xy, r, shift, scale, kind, truth = task
    rng = np.random.default_rng([seed + 191, idx])
    keep = residual(xy, r, shift, scale)
    rest = xy[keep]
    if kind == "rotation" and len(rest):
        rest = rotate_groups(rest - shift, rng) + shift
    result, good = detect(rest, rng)
    indices = np.flatnonzero(keep)[good] if good is not None else []
    if truth is not None:
        result["true_secondary"] = int(truth[indices].sum())
    return dict(
        file=name, kind=kind, peaks=len(xy), residual=len(rest), **result
    ), indices


def real():
    choice = pd.read_csv(SOURCE / "selected/choices.csv").set_index("file")
    opts = pd.read_csv(
        SOURCE / "orientations.csv", float_precision="round_trip"
    ).set_index("option")
    frames, items = real_tasks(Path("results/initial"))
    tasks = []
    points = {}
    for name, xy, _ in items:
        if name not in choice.index:
            continue
        opt = opts.loc[choice.loc[name, "option"]]
        r = opt[COLS].values.astype(float).reshape(3, 3)
        shift = opt[["dx", "dy"]].values.astype(float)
        tasks.append(
            (
                len(tasks),
                name,
                xy,
                r,
                shift,
                calibration / opt.calibration,
                "real",
                None,
            )
        )
        points[name] = xy + frames.loc[name, ["center_x", "center_y"]].values
    if len(tasks) != len(choice):
        raise ValueError("Incomplete inventory")
    return tasks, points


def simulated(n=100):
    rng = np.random.default_rng(seed + 192)

    def lattice(count):
        while True:
            r = Rotation.random(random_state=rng).as_matrix()
            q = grid @ basis @ r
            keep = visible(q * calibration) & (np.linalg.norm(q[:, :2], axis=1) < 120)
            if keep.sum() >= count:
                return r, rng.permutation(q[keep, :2])[:count]

    for i in range(n):
        r, a = lattice(30)
        _, b = lattice(22)
        noise = rng.uniform(-120, 120, (16, 2))
        shift = rng.uniform(-0.5, 0.5, 2)
        jitter = rng.normal(0, 0.55, (68, 2))
        order = rng.permutation(68)
        for label, second in [("double", b), ("simple", rotate_groups(b, rng))]:
            xy = (np.vstack([a, second, noise]) + shift + jitter)[order]
            truth = (
                np.r_[np.zeros(30), np.ones(22), np.zeros(16)][order]
                if label == "double"
                else np.zeros(68)
            )
            yield (10000 + i, str(i), xy, r, shift, 1.0, label, truth)


def scan(out):
    out.mkdir(parents=True, exist_ok=False)
    tasks, points = real()
    controls = [
        (1000 + j * len(tasks) + i, *t[1:6], "rotation", None)
        for j in range(3)
        for i, t in enumerate(tasks)
    ]
    with ProcessPoolExecutor(12) as pool:
        for name, items in [
            ("real", tasks),
            ("simulation", list(simulated())),
            ("rotation", controls),
        ]:
            results = list(pool.map(evaluate, items))
            frame = pd.DataFrame([x[0] for x in results])
            frame.to_csv(out / (name + ".csv"), index=False)
            print(frame.groupby("kind").candidate.agg(["sum", "size"]), flush=True)
            if name == "real":
                rows = [
                    (d["file"], i, *points[d["file"]][i])
                    for d, idx in results
                    if d["candidate"]
                    for i in idx
                ]
                pd.DataFrame(rows, columns=["file", "index", "x", "y"]).to_csv(
                    out / "secondary.csv", index=False
                )


def overlaps(pred, spots):
    distances = pd.Series(np.inf, index=pred.index)
    for name, g in spots.groupby("file"):
        xy = pred[pred.file == name]
        distances.loc[xy.index] = cKDTree(g[["x", "y"]]).query(xy[["x", "y"]])[0]
    return distances


def merge(out):
    choice = pd.read_csv(SOURCE / "selected/choices.csv").set_index("file")

    def selected(name):
        d = pd.read_csv(SOURCE / name, float_precision="round_trip")
        return d[d.option == d.file.map(choice.option)].copy()

    raw = selected("indices.csv")
    pred = selected("measurements.csv")
    spots = pd.read_csv(out / "secondary.csv")
    dist = overlaps(pred, spots)
    pred.loc[dist <= 7].assign(distance=dist[dist <= 7]).to_csv(
        out / "proximity.csv", index=False
    )
    rows = []
    jobs = []
    with ThreadPoolExecutor(3) as pool:
        for label, keep in [
            ("mask", dist > 7),
            ("exclusion", ~pred.file.isin(spots.file)),
        ]:
            data = pred.loc[keep]
            subset = raw[raw.file.isin(data.file)]
            table, _, choices = evaluate_merge(subset, data, True)
            path = out / label
            path.mkdir()
            choices.to_csv(path / "choices.csv")
            table.to_csv(path / "intensities.csv")
            for cutoff, q in CUTS.items():
                target = path / cutoff
                target.mkdir()
                t = table.loc[table.q <= q, ["direct", "err_direct", "size"]].copy()
                t.columns = ["mean", "sigma", "size"]
                if not np.isfinite(t.values).all() or (t.sigma <= 0).any():
                    raise ValueError(target)
                write_hkl(t, target)
                baseline = pd.read_csv(
                    SOURCE / "selected" / cutoff / "merging.csv"
                ).set_index(["h", "k", "l"])
                rows.append(
                    dict(
                        method=label,
                        cut=cutoff,
                        frames=data.file.nunique(),
                        measurements=len(data),
                        removed=int((~keep).sum()),
                        unique=len(t),
                        common=len(t.index.intersection(baseline.index)),
                        cc_baseline=t["mean"].corr(baseline["mean"]),
                    )
                )
                jobs.append(pool.submit(run_shelxt, target))
        for row, job in zip(rows, jobs):
            row["shelxt"] = job.result()
    pd.DataFrame(rows).to_csv(out / "merging.csv", index=False)


def blind_control(task):
    idx, name, xy, _, _, _, kind, truth = task
    fit = train(xy)
    if fit is None or fit[1][1].sum() < 12:
        return dict(file=name, kind=kind, indexed=False, candidate=False)
    _, (_, good, _, r), shift, scale = fit
    row, indices = evaluate((idx, name, xy, r, shift, scale, kind, truth))
    return dict(
        file=name,
        kind=kind,
        indexed=True,
        candidate=row["candidate"],
        primary_hits=int(good.sum()),
        secondary_hits=row["secondary"],
        second_in_primary=int(truth[good].sum()),
        second_in_secondary=int(truth[indices].sum()),
    )


def repeat_candidate(task):
    idx, name, xy, r, shift, scale, _, _ = task
    rest = xy[residual(xy, r, shift, scale)]
    row, _ = detect(rest, np.random.default_rng([seed + 202, idx]))
    return dict(
        file=name, trial=idx, confirmed=row["confirmed"], candidate=row["candidate"]
    )


def controls(out):
    candidates = pd.read_csv(out / "real.csv").query("candidate").file
    tasks, _ = real()
    repeats = [(i, *t[1:]) for t in tasks if t[1] in set(candidates) for i in range(10)]
    with ProcessPoolExecutor(12) as pool:
        pd.DataFrame(pool.map(repeat_candidate, repeats)).to_csv(
            out / "stability.csv", index=False, mode="x"
        )
        pd.DataFrame(pool.map(blind_control, simulated())).to_csv(
            out / "blind.csv", index=False, mode="x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    scan(out)
    controls(out)
    merge(out)
