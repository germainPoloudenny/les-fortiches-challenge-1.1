"""Estimate global calibration from the radial distances of indexed spots."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from src.diffraction.indexing.indexing import basis
from src.diffraction.indexing.multi_index import real_tasks
from src.diffraction.validation.simulation import calibration, seed

SOURCE = Path("results/initial")
PREVIOUS = Path("results/reindexing")
MODELS = ("fixed", "global", "ellipse")


def radial(item, keys, opt):
    # Recover the peaks from the initial fit without using intensities as identifiers.
    name, points, _ = item
    rotation = np.array([[opt[f"r{i}{j}"] for j in range(3)] for i in range(3)])
    pred = (keys @ basis @ rotation)[:, :2]
    xy = points - np.array([opt["dx"], opt["dy"]])
    distance, ix = cKDTree(xy).query(pred * calibration / opt["calibration"])
    if distance.max() > 1.60001 or len(set(ix)) != len(ix):
        raise ValueError(f"Inconsistent peak matches for {name}")
    return pd.DataFrame(
        dict(file=name, x=xy[ix, 0], y=xy[ix, 1], target=np.linalg.norm(pred, axis=1))
    )


def previous_data():
    frames, tasks = real_tasks(SOURCE)
    opts = (
        pd.read_csv(PREVIOUS / "orientations.csv")
        .query("rank==1 and spots>=12")
        .set_index("file")
    )
    keys = {
        name: g[["h", "k", "l"]].to_numpy()
        for name, g in pd.read_csv(PREVIOUS / "candidates.csv").groupby("file")
    }
    names = np.random.default_rng(seed + 11).permutation(sorted(frames.index))
    test = set(names[::4])
    distances = pd.concat(
        [radial(t, keys[t[0]], opts.loc[t[0]]) for t in tasks if t[0] in opts.index],
        ignore_index=True,
    )
    split = pd.Series(frames.index.isin(test), index=frames.index, name="test")
    return distances, split


def matrix(params):
    # Map measured vectors to the nominal coordinate system.
    s = params[0]
    a, b = params[1:] if len(params) == 3 else (0.0, 0.0)
    return np.array([[s + a, b], [b, s - a]])


def residual(data, correction):
    return (
        np.linalg.norm(data[["x", "y"]].values @ correction, axis=1)
        - data.target.to_numpy()
    )


def fit(data):
    weights = 1 / np.sqrt(data.groupby("file").file.transform("size").to_numpy())
    weights /= np.median(weights)
    models = {"fixed": np.eye(2)}
    for label, start in [("global", [1.0]), ("ellipse", [1.0, 0.0, 0.0])]:
        result = least_squares(
            lambda p: weights * residual(data, matrix(p)),
            start,
            loss="soft_l1",
            f_scale=0.6,
        )
        if not result.success or np.linalg.matrix_rank(result.jac) < len(start):
            raise ValueError("Could not determine calibration")
        models[label] = matrix(result.x)
    return models


def real(out):
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    from src.diffraction.indexing.multi_index import run_real
    from src.diffraction.validation.thresholds import run_shelxt, coverage
    from src.diffraction.structure.reflections import merge, observations
    from src.diffraction.axes.disambiguation import solve, alternatives

    distances, split = previous_data()
    split.to_csv(out / "partition.csv")
    held = distances.file.map(split)
    models = fit(distances[~held])
    all_results = []
    jobs = []
    with ProcessPoolExecutor(12) as pool, ThreadPoolExecutor(1) as solver:
        for label, corr in models.items():
            path = out / label
            path.mkdir()
            np.savetxt(path / "correction.txt", corr)
            run_real(pool, SOURCE, path, correction=corr)
            df = alternatives(pd.read_csv(path / "candidates.csv"))
            selected = df[df.groupby("file").file.transform("size") >= 12]
            choices, report = solve(selected)
            choices.to_csv(path / "choices.csv")
            swap = selected.file.map(choices.collective_B)
            stats = merge(selected, swap, path)
            stats.update(coverage(observations(selected, swap)))
            test = selected[selected.file.map(split)]
            stats.update(
                model=label,
                held_frames=test.file.nunique(),
                held_spots=len(test),
                held_radial_px=np.median(abs(residual(distances[held], corr))),
                held_refined_px=test.error_px.median(),
                agreement=report["collective"]
                / sum(f["weight"] for f in report["held_out"]),
            )
            print(stats, flush=True)
            all_results.append(stats)
            jobs.append(solver.submit(run_shelxt, path))
        for stats, job in zip(all_results, jobs):
            stats["shelxt"] = job.result()
    pd.DataFrame(all_results).to_csv(out / "summary.csv", index=False)


def simulated_cases(truth, n, random_seed):
    from src.diffraction.validation.indexing_control import patterns

    for (name, xy, counts), keys, factor in patterns(n, random_seed):
        # Remove the simulated scale variation before injecting the distortion.
        yield (name, (xy / factor) @ np.linalg.inv(truth), counts), keys


def simulate(out):
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from src.diffraction.indexing.multi_index import search
    from src.diffraction.validation.indexing_control import measure

    records = []
    details = []
    with ProcessPoolExecutor(12) as pool:
        for case, truth in [
            ("control", np.eye(2)),
            ("distortion", matrix([1.003, 0.004, 0.003])),
        ]:
            train = [
                t
                for t, _ in simulated_cases(truth, 50, seed + 20)
                if not t[0].startswith("null")
            ]
            parts = []
            for item, (rows, opts) in zip(train, pool.map(search, train), strict=True):
                if len(rows) >= 12:
                    keys = np.array([row[1:4] for row in rows])
                    parts.append(radial(item, keys, opts[0]))
            models = fit(pd.concat(parts, ignore_index=True))
            tests = list(simulated_cases(truth, 60, seed + 21))
            for label, corr in models.items():
                results = pool.map(
                    partial(search, correction=corr), [item for item, _ in tests]
                )
                batch = []
                for ((name, _, _), keys), (rows, _) in zip(tests, results, strict=True):
                    batch.append(
                        dict(
                            case=case,
                            model=label,
                            file=name,
                            **measure(rows if len(rows) >= 12 else [], keys),
                        )
                    )
                details.extend(batch)
                frame = pd.DataFrame(batch)
                null = frame.file.str.startswith("null")
                stats = dict(
                    case=case,
                    model=label,
                    train_used=len(parts),
                    positive=int((~null).sum()),
                    success=int(frame.success.sum()),
                    accepted=int((frame.assigned[~null] > 0).sum()),
                    controls=int(null.sum()),
                    false_positive=int((frame.assigned[null] > 0).sum()),
                    matrix_error=float(np.linalg.norm(corr - truth, ord=2)),
                )
                for key, m in [("estimated", corr), ("truth", truth)]:
                    stats.update(
                        {f"{key}_{i}{j}": m[i, j] for i, j in [(0, 0), (0, 1), (1, 1)]}
                    )
                records.append(stats)
                print(stats, flush=True)
    pd.DataFrame(records).to_csv(out / "simulation.csv", index=False)
    pd.DataFrame(details).to_csv(out / "simulation_details.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    simulate(out)
    real(out)
