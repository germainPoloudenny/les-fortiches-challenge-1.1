"""Fit Gaussian spot centers and compare two bases with weights and fixed indices."""

import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from src.diffraction.axes.axis_probabilities import held_errors, solvers
from src.diffraction.validation.partiality_control import merge
from src.diffraction.validation.positive_control import KEYS, crystal, generate, intensities
from src.diffraction.axes.disambiguation import HKL, axis_inputs, matrix, optimize, weights
from src.diffraction.indexing.indexing import basis
from src.diffraction.indexing.peaks import extract
from src.diffraction.validation.simulation import calibration, seed
from src.diffraction.structure.reflections import swap_axes
from src.diffraction.validation.holdout import source_data, train

ROOT = Path("results")
SIM = {
    "sim299": ROOT / "test_partiality/intermediate/partiality/0.00055/missing",
    "sim41": ROOT / "partiality/0.00025/missing",
}
Y, X = np.mgrid[-4:5, -4:5].reshape(2, -1)
RING = X**2 + Y**2 >= 16
U, _, VT = np.linalg.svd((swap_axes(np.eye(3)) @ basis).T @ basis)
TURN = U @ VT


def centroid(image, point):
    x, y = np.rint(point).astype(int)
    if min(x, y) < 4 or x + 4 >= image.shape[1] or y + 4 >= image.shape[0]:
        raise ValueError("Spot outside the field of view")
    obs = image[y + Y, x + X].astype(float)
    bg = np.median(obs[RING])
    noise = max(1.0, 1.4826 * np.median(abs(obs[RING] - bg)))
    sigma = np.sqrt(noise**2 + np.maximum(0, obs - bg))

    def model(p):
        a, b, s, t, h, c, d, e = p
        u, v = (X - a) / s, (Y - b) / t
        peak = h * np.exp(-0.5 * (u * u + v * v))
        return peak + c + d * X + e * Y, np.stack(
            [
                peak * u / s,
                peak * v / t,
                peak * u * u / s,
                peak * v * v / t,
                peak / h,
                np.ones_like(X),
                X,
                Y,
            ],
            axis=1,
        )

    result = least_squares(
        lambda p: (model(p)[0] - obs) / sigma,
        [*(point - [x, y]), 1.2, 1.2, max(1, obs.max() - bg), bg, 0, 0],
        jac=lambda p: model(p)[1] / sigma[:, None],
        bounds=(
            [-2, -2, 0.55, 0.55, 1e-4, -np.inf, -np.inf, -np.inf],
            [2, 2, 3, 3, np.inf, np.inf, np.inf, np.inf],
        ),
        loss="soft_l1",
        f_scale=2,
        max_nfev=35,
        x_scale="jac",
    )
    center = result.x[:2] + [x, y]
    if (
        not result.success
        or result.active_mask[:5].any()
        or np.linalg.norm(center - point) > 1.5
        or np.linalg.matrix_rank(result.jac) < 8
    ):
        return point, 1.5, False
    cov = np.linalg.inv(result.jac.T @ result.jac) * max(
        1, 2 * result.cost / (len(X) - 8)
    )
    uncertainty = np.sqrt(np.trace(cov[:2, :2]) / 2)
    if not np.isfinite(uncertainty) or uncertainty > 1:
        return point, 1.5, False
    return center, uncertainty, True


def scores(xy, keys, r, scale, errors):
    # The 0.5-pixel floor accounts for residual geometric errors.
    var = errors**2 + 0.5**2
    w = 1 / var
    xy = xy - np.average(xy, axis=0, weights=w)

    def fit(keys, rotation):
        lattice = keys @ basis @ rotation * scale
        lattice -= np.average(lattice, axis=0, weights=w)

        def residual(p):
            delta = (lattice @ Rotation.from_rotvec(p).as_matrix())[:, :2] - xy
            return delta

        sol = least_squares(
            lambda p: (residual(p) * np.sqrt(w[:, None])).ravel(),
            np.zeros(3),
            bounds=(-0.025, 0.025),
            max_nfev=2000,
            ftol=1e-7,
        )
        if not sol.success:
            raise RuntimeError("Refit failed")
        return np.sqrt(np.average((residual(sol.x) ** 2).sum(axis=1), weights=w))

    return fit(keys, r), fit(swap_axes(keys), TURN @ r)


def one(task):
    name, frame, info, level = task
    keys = frame[HKL].to_numpy()
    truth = None
    if level == "real":
        center, shift, scale, r, points = info
        with zipfile.ZipFile("data/raw.zip") as archive:
            image = tifffile.imread(io.BytesIO(archive.read("raw/" + name)))
        expected = (keys @ basis @ r)[:, :2] * scale + center + shift
        dist, idx = cKDTree(points[:, :2]).query(expected)
        if max(dist) > 1.60001 or len(set(idx)) != len(keys):
            raise ValueError(name)
        selected = points[idx]
    else:
        width = 0.00055 if level == "sim299" else 0.00025
        image, truth, _, _ = generate(
            int(name.split("_")[1]), "missing", info, width
        )
        stream = io.BytesIO()
        tifffile.imwrite(stream, image)
        _, center, points, _ = extract((name, stream.getvalue()))
        _, (indices, good, _, r), _, scale = train(points[:, :2] - center)
        np.testing.assert_array_equal(indices[good], keys)
        selected = points[good]
    np.testing.assert_allclose(selected[:, 2], frame.counts.values)
    xy = selected[:, :2]
    refined, error, ok = zip(*(centroid(image, x) for x in xy))
    refined = np.array(refined)
    err = np.asarray(error)
    a, b = scores(refined, keys, r, scale, err)
    c, d = scores(refined, keys, r, scale, np.zeros_like(err))
    row = dict(
        file=name,
        n=len(keys),
        accepted=sum(ok),
        rms_A=a,
        rms_B=b,
        unweighted_A=c,
        unweighted_B=d,
    )
    spots = frame[["file", *HKL]].copy()
    spots["x"], spots["y"] = xy.T
    spots["new_x"], spots["new_y"] = refined.T
    spots["sigma_px"] = err
    spots["accepted"] = ok
    spots["shift"] = np.linalg.norm(refined - xy, axis=1)
    if truth is not None:
        dist, ix = cKDTree(truth).query(xy)
        spots["before"] = np.where(dist < 2, dist, np.nan)
        spots["after"] = np.where(
            dist < 2, np.linalg.norm(refined - truth[ix], axis=1), np.nan
        )
    return row, spots


def tasks(level, raw):
    if level == "real":
        centers = pd.read_csv(ROOT / "initial/frames.csv").set_index("file")
        opts = pd.read_csv(
            ROOT / "precession/orientations.csv", float_precision="round_trip"
        ).set_index("option")
        pts = {
            k: g[["x", "y", "counts"]].values
            for k, g in pd.read_csv(ROOT / "initial/peaks.csv").groupby("file")
        }
    else:
        values = intensities(crystal(), KEYS)
        values *= 200000 / values.max()
    for name, g in raw.groupby("file"):
        if level == "real":
            o = opts.loc[g.option.iloc[0]]
            r = (
                o[[f"r{i}{j}" for i, j in np.ndindex(3, 3)]]
                .values.astype(float)
                .reshape(3, 3)
            )
            center = centers.loc[name, ["center_x", "center_y"]].values
            info = (
                center,
                np.array([o.dx, o.dy]),
                calibration / o.calibration,
                r,
                pts[name],
            )
        else:
            info = values
        yield name, g, info, level


def data(level):
    if level == "real":
        return source_data(ROOT / "validation")[1:]
    return pd.read_csv(SIM[level] / "candidates.csv"), None


def measure(out):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(12) as pool:
        for level in ["real", *SIM]:
            raw, _ = data(level)
            path = out / level
            path.mkdir()
            rows, spots = zip(*pool.map(one, tasks(level, raw)))
            pd.DataFrame(rows).to_csv(path / "geometry.csv", index=False)
            t = pd.concat(spots)
            t.to_csv(path / "spots.csv", index=False)
            print(level, len(t), t.accepted.sum(), t["shift"].median(), flush=True)


def assess_case(out, level):
    path = out / level
    geom = pd.read_csv(path / "geometry.csv").set_index("file")
    raw, pred = data(level)
    rms, prior, contrasts = axis_inputs(raw)
    geom = geom.loc[rms.index]
    priors = {
        "initial": prior,
        "gaussian": np.clip(
            (geom.unweighted_B - geom.unweighted_A).values / 0.05, -2, 2
        ),
        "weighted": np.clip((geom.rms_B - geom.rms_A).values / 0.05, -2, 2),
    }
    w = weights(matrix(contrasts, rms.index))
    linked = w.any(axis=1)
    final = {k: optimize(w, v) for k, v in priors.items()}
    checks = []
    stable = {k: np.zeros(len(rms), int) for k in final}
    families = np.random.default_rng(seed).permutation(contrasts.family.unique())
    for i, sub in enumerate(np.array_split(families, 5)):
        mask = contrasts.family.isin(sub)
        learn = contrasts[~mask]
        graph = weights(matrix(learn, rms.index))
        fit = {k: optimize(graph, v) for k, v in priors.items()}
        for k, s in fit.items():
            sign = -1 if s[linked] @ final[k][linked] < 0 else 1
            stable[k] += sign * s == final[k]
        checks.append(
            held_errors(learn, contrasts[mask], rms.index, fit).assign(fold=i)
        )
    errors = pd.concat(checks)
    errors.to_csv(path / "predictions.csv", index=False)
    unstable = linked & (stable["initial"] < 5)
    decisions = pd.DataFrame(index=rms.index)
    rows = []
    tables = {}
    for k, s in final.items():
        decisions[k] = s < 0
        decisions[k + "_stable"] = stable[k]
        part = errors[errors.file.isin(rms.index[unstable])]
        row = dict(
            case=level,
            method=k,
            frames=len(s),
            linked=linked.sum(),
            stable=(linked & (stable[k] == 5)).sum(),
            new_stable=(unstable & (stable[k] == 5)).sum(),
            lost=(linked & ~unstable & (stable[k] < 5)).sum(),
            changed=(s != final["initial"]).sum(),
            mae=(errors[k] - errors.contrast).abs().mean(),
            cc=errors[k].corr(errors.contrast),
            unstable_mae=(part[k] - part.contrast).abs().mean(),
        )
        if level != "real":
            truth = (
                pd.read_csv(SIM[level] / "frames.csv").set_index("file").loc[rms.index]
            )
            for label, sign in [("geometry", priors[k]), ("combined", s)]:
                row[label] = (
                    np.where(sign < 0, truth.swap, truth.same).sum()
                    / truth.assigned.sum()
                )
        elif k != "initial":
            tables[k] = merge(raw, pred, decisions[k])
        rows.append(row)
    decisions.to_csv(path / "choices.csv")
    if level == "real":
        baseline = (
            pd.read_csv(ROOT / "validation/316/choices.csv")
            .set_index("file")
            .loc[rms.index]
        )
        assert (
            baseline.swap.eq(decisions.initial).all()
            and baseline.stable.eq(decisions.initial_stable).all()
        )
    return rows, tables


def evaluate(out):
    stats = []
    for level in (*SIM, "real"):
        records, tables = assess_case(out, level)
        stats.extend(records)
        print(level, records, flush=True)
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
    solvers(out, tables, "shelxt.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    measure(out)
    evaluate(out)
