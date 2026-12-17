"""Check predictions by holding out groups of opposite peaks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

from src.diffraction.indexing.peaks import detect, refine_center
from src.diffraction.indexing.multi_index import seeds, refine_joint, cone_distance
from src.diffraction.indexing.indexing import basis, inverse
from src.diffraction.validation.simulation import seed
from src.diffraction.validation.indexing_control import patterns, measure
from src.diffraction.indexing.precession import evaluate
from src.diffraction.intensities.merging import CUTS, pearson, write_hkl, run_shelxt

SOURCE = Path("results/precession")
REPEATS = 5
CONTROLS = 128


def groups(xy):
    # Keep each pair and its potentially ambiguous neighbors in the same component.
    paired = np.linalg.norm(xy[:, None] + xy[None, :], axis=2) < 4
    return connected_components(csr_matrix(paired), directed=False)[1]


def partition(labels, rng):
    order = rng.permutation(np.unique(labels))
    sizes = np.bincount(labels)[order]
    k = 1 + np.argmin(abs(sizes.cumsum()[:-1] - 0.3 * len(labels)))
    return np.isin(labels, order[:k])


def train(xy):
    best = None
    for rotation in seeds(xy):
        first = refine_joint(rotation, xy)
        if first is None:
            continue
        _, fit, center, scale = first
        trial = refine_joint(fit[3], xy, cone=True, center=center, scale=scale)
        if trial is not None and (best is None or trial[0] > best[0]):
            best = trial
    return best


def hits(xy, rotations, scale):
    plane = np.column_stack([xy / scale, np.zeros(len(xy))])
    keys = np.rint(plane @ (rotations.transpose(0, 2, 1) @ inverse))
    pred = keys @ (basis @ rotations)
    distance = np.linalg.norm(pred[:, :, :2] * scale - xy, axis=2)
    excess = cone_distance(pred.reshape(-1, 3)).reshape(distance.shape)
    return (
        (distance < 1.6)
        & (abs(excess) < 1.3)
        & (abs(pred[:, :, 2]) < 5)
        & np.any(keys != 0, axis=2)
    )


def assess_one(task):
    number, name, points, center_for_pairs, truth = task
    labels = groups(points - center_for_pairs)
    records = []
    for trial in range(REPEATS):
        rng = np.random.default_rng([seed + 61, number, trial])
        held = partition(labels, rng)
        center, _ = refine_center(points[~held], np.zeros(2))
        fit = train(points[~held] - center)
        row = dict(
            file=name,
            trial=trial,
            peaks=len(points),
            held=int(held.sum()),
            held_groups=len(np.unique(labels[held])),
            test_ids=" ".join(map(str, np.flatnonzero(held))),
            fitted=fit is not None,
            score=0.0,
        )
        if fit is not None:
            _, (_, _, _, rotation), offset, scale = fit
            angles = rng.uniform(0, 2 * np.pi, CONTROLS)
            rotated = rotation @ Rotation.from_euler("z", angles).as_matrix()
            random = Rotation.random(CONTROLS, random_state=rng).as_matrix()
            matrices = np.concatenate([rotation[None], rotated, random])
            matches = hits(points[held] - center - offset, matrices, scale)
            # Give an opposite pair the same total weight as an isolated peak.
            weights = 1 / np.bincount(labels[held])[labels[held]]
            rates = np.average(matches, axis=1, weights=weights)
            az = rates[1 : CONTROLS + 1]
            row.update(
                hits=int(matches[0].sum()),
                rate=rates[0],
                azimuth=az.mean(),
                random3d=rates[CONTROLS + 1 :].mean(),
                score=rates[0] - az.mean(),
            )
        records.append(row)
    summary = dict(
        file=name,
        score=np.mean([r["score"] for r in records]),
        fits=sum(r["fitted"] for r in records),
    )
    if truth is not None:
        full = train(points)
        rows = []
        if full is not None:
            keys, valid, _, _ = full[1]
            if valid.sum() >= 12:
                rows = [
                    [name, *keys[i], len(points) - i] for i in np.flatnonzero(valid)
                ]
        summary.update(measure(rows, truth))
    return records, summary


def tasks():
    options = pd.read_csv(SOURCE / "geometric/choices.csv")
    centers = pd.read_csv("results/initial/frames.csv").set_index("file")
    with zipfile.ZipFile("data/raw.zip") as archive:
        for i, name in enumerate(sorted(options.file)):
            p = detect(archive.read("raw/" + name))[:, :2]
            xy = p[1:] - p[0]
            xy = xy[np.linalg.norm(xy, axis=1) > 12]
            center = centers.loc[name, ["center_x", "center_y"]].values - p[0]
            if len(xy) != centers.loc[name, "peaks"]:
                raise ValueError(name)
            yield i, name, xy, center, None


def simulated():
    for i, ((name, xy, _), truth, _) in enumerate(patterns(100, seed + 62)):
        yield 10000 + i, name, xy, np.zeros(2), truth


def validate(pool, out, source, label):
    records, summary = zip(*pool.map(assess_one, source()))
    detail = pd.DataFrame([r for part in records for r in part])
    detail.to_csv(out / f"draws_{label}.csv", index=False)
    scores = pd.DataFrame(summary).sort_values(
        ["score", "file"], ascending=[False, True]
    )
    scores.to_csv(out / f"{label}.csv", index=False)
    print(label, scores.describe().round(3), flush=True)
    return scores


SIZES = (100, 150, 240, 316)


def source_data(out):
    files = pd.read_csv(out / "scores.csv").file.to_numpy()
    chosen = pd.read_csv(SOURCE / "geometric/choices.csv")
    if len(files) != SIZES[-1] or set(files) != set(chosen.file):
        raise ValueError("Incompatible frame list")

    def read(name):
        data = pd.read_csv(SOURCE / name, float_precision="round_trip")
        part = data[data.option.isin(chosen.option)]
        if (
            set(part.file) != set(files)
            or not part.groupby("file").option.nunique().eq(1).all()
        ):
            raise ValueError(name)
        return part

    return files, read("indices.csv"), read("measurements.csv")


def nested(files, trial):
    rng = np.random.default_rng([seed + 63, trial])
    left, right = [], []
    start = 0
    for end in SIZES:
        a, b = np.split(rng.permutation(files[start:end]), 2)
        left.extend(a)
        right.extend(b)
        yield str(end), left.copy(), right.copy()
        start = end
    yield (
        "random150",
        rng.choice(left, 75, replace=False),
        rng.choice(right, 75, replace=False),
    )


def batch(task):
    out, trials = task
    names, raw, pred = source_data(out)
    records = []
    for trial in trials:
        tables = {}
        for label, left, right in nested(names, trial):
            for side, files in enumerate([left, right]):
                t, strong, _ = evaluate(
                    raw[raw.file.isin(files)], pred[pred.file.isin(files)]
                )
                tables[label, side] = t
        common = tables["316", 0].index
        for t in tables.values():
            common = common.intersection(t.index)
        for label in [*map(str, SIZES), "random150"]:
            a, b = (tables[label, i] for i in [0, 1])
            for scope, keys in [
                ("intersection", common),
                ("all", a.index.intersection(b.index)),
            ]:
                x, y = a.loc[keys], b.loc[keys]
                for shell, mask in [
                    ("total", x.q > 0),
                    ("1<d<1.2", (x.q > 1 / 1.2) & (x.q < 1)),
                    ("d<=1", x.q >= 1),
                ]:
                    records.append(
                        dict(
                            trial=trial,
                            selection=label,
                            scope=scope,
                            shell=shell,
                            common=int(mask.sum()),
                            cc=pearson(x.direct.values[mask], y.direct.values[mask]),
                        )
                    )
    return records


def solvers(out):
    names, raw, pred = source_data(out)
    jobs = []
    stats = []
    with ThreadPoolExecutor(3) as pool:
        for size in SIZES:
            files = names[:size]
            path = out / str(size)
            path.mkdir()
            table, strong, rms = evaluate(
                raw[raw.file.isin(files)], pred[pred.file.isin(files)], True
            )
            table.to_csv(path / "intensities.csv")
            rms.to_csv(path / "choices.csv")
            for label, cut in CUTS.items():
                target = path / label
                target.mkdir()
                selected = table.loc[
                    table.q <= cut, ["direct", "err_direct", "size"]
                ].copy()
                selected.columns = ["mean", "sigma", "size"]
                if (
                    not np.isfinite(selected.values).all()
                    or (selected.sigma <= 0).any()
                ):
                    raise ValueError(target)
                write_hkl(selected, target)
                stats.append(
                    dict(
                        frames=size,
                        limit=label,
                        indexed_unique=len(strong),
                        sampled=len(selected),
                        linked=int(rms.linked.sum()),
                        stable=int((rms.linked & (rms.stable == 5)).sum()),
                    )
                )
                jobs.append(pool.submit(run_shelxt, target))
        for row, job in zip(stats, jobs):
            row["shelxt"] = job.result()
    pd.DataFrame(stats).to_csv(out / "shelxt.csv", index=False)


def compare(out):
    with ProcessPoolExecutor(12) as pool:
        jobs = [pool.submit(batch, (out, range(i, i + 5))) for i in range(0, 100, 5)]
        solvers(out)
        detail = pd.DataFrame([r for job in jobs for r in job.result()])
    detail.to_csv(out / "splits.csv", index=False)
    detail.groupby(["scope", "shell", "selection"]).agg(
        n=("cc", "count"),
        common=("common", "median"),
        cc_half=("cc", "median"),
        p05=("cc", lambda s: s.quantile(0.05)),
        p95=("cc", lambda s: s.quantile(0.95)),
    ).to_csv(out / "summary.csv")


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(16) as pool:
        for source, label in [(tasks, "scores"), (simulated, "simulation")]:
            validate(pool, out, source, label)
    compare(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
