"""Alternately refine tilts, scales and shared intensities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from src.diffraction.validation.partiality_control import merge
from src.diffraction.validation.positive_control import crystal, ideal_table, inspect, solve
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.intensities.integration import write_hkl
from src.diffraction.intensities.partiality import fraction
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import precession, reciprocal, seed, wavelength
from src.diffraction.structure.reflections import canonical, swap_axes


def recover(v, offset):
    """Return the beam direction in crystal coordinates up to the sign of the plane normal."""
    z = (offset - wavelength * np.sum(v * v, axis=1) / 2) / np.cos(precession)
    b, _, rank, _ = np.linalg.lstsq(v, z, rcond=None)
    if rank == 2:
        normal = np.linalg.svd(v, full_matrices=False)[2][-1]
        b += np.sqrt(max(0, 1 - b @ b)) * normal
    if rank < 2 or abs(np.linalg.norm(b) - 1) > 1e-6 or np.max(abs(v @ b - z)) > 1e-8:
        raise ValueError("Inconsistent geometry")
    return b / np.linalg.norm(b)


def project(v, b):
    z = (v * b).sum(axis=1)
    q2 = (v * v).sum(axis=1)
    return z * np.cos(precession) + wavelength * q2 / 2, np.sqrt(
        np.maximum(0, q2 - z * z)
    ) * np.sin(precession)


def profile(v, b, width):
    offset, radius = project(v, b)
    # Use a floor to limit amplification outside the initial cone.
    return np.maximum(
        fraction(offset, radius, width),
        0.2 * fraction(np.zeros_like(offset), radius, width),
    )


def split(keys, files):
    a = canonical(keys)
    b = canonical(swap_axes(keys))
    _, i = np.unique(np.vstack([a, b]), axis=0, return_inverse=True)
    family = np.minimum(*np.split(i.ravel(), 2))
    _, group = np.unique(np.stack([family, files], axis=1), axis=0, return_inverse=True)
    return (
        5 * np.random.default_rng(seed + 97).random(group.size)[group.ravel()]
    ).astype(int)


def fit(v, beam, files, ids, y, width, train, refine=True, iterations=6):
    if width is None and refine:
        raise ValueError("Refinement requires a width")
    n = len(beam)
    b = beam.copy()
    scale = np.zeros(n)
    trace = []

    def sums(idx, x):
        return np.bincount(idx[train], weights=x[train], minlength=idx.max() + 1)

    # Count each family of equivalent indices once per frame.
    _, pair = np.unique(np.stack([files, ids], axis=1), axis=0, return_inverse=True)
    pair = pair.ravel()
    weight = 1 / np.maximum(1, sums(pair, np.ones(len(y)))[pair])
    support = sums(ids, weight)[ids] - sums(pair, weight)[pair]
    valid = support >= 2 - 1e-6
    anchor = beam.copy()
    for step in range(iterations + 1):
        p = np.ones_like(y) if width is None else profile(v, b[files], width)
        value = y - np.log(p) - scale[files]
        other = sums(ids, weight * value)[ids] - sums(pair, weight * value)[pair]
        residual = value - other / np.maximum(1, support)
        if step == iterations:
            break
        w = weight * valid * np.minimum(1, 0.6 / np.maximum(abs(residual), 1e-8))

        def total(x):
            return np.bincount(files[train], weights=(w * x)[train], minlength=n)

        delta = total(residual) / (total(1) + 1)
        scale += 0.7 * delta
        if refine:
            offset, radius = project(v, b[files])
            eps = width * 0.02
            floor = 0.2 * fraction(np.zeros_like(offset), radius, width)

            def logp(x):
                return np.log(np.maximum(fraction(x, radius, width), floor))

            slope = (logp(offset + eps) - logp(offset - eps)) / (2 * eps)
            jac = slope[:, None] * v * np.cos(precession)
            jac -= b[files] * np.sum(jac * b[files], axis=1)[:, None]
            reg = (0.45 / 0.0015) ** 2
            lhs = np.stack(
                [total(jac[:, i] * jac[:, j]) for i, j in np.ndindex(3, 3)], axis=1
            ).reshape(n, 3, 3)
            rhs = np.stack(
                [total(col * (residual - delta[files])) for col in jac.T], axis=1
            )
            db = np.linalg.solve(
                lhs + reg * np.eye(3), (rhs - reg * (b - anchor))[:, :, None]
            )[:, :, 0]
            change = b - anchor + 0.65 * db
            change /= np.maximum(1, np.linalg.norm(change, axis=1)[:, None] / 0.003)
            b = anchor + change
            b /= np.linalg.norm(b, axis=1)[:, None]
        trace.append(
            dict(
                step=step,
                train_mae=np.mean(abs(residual[train & valid])),
                tilt_deg=np.rad2deg(np.linalg.norm(b - anchor, axis=1)).mean(),
            )
        )
    return b, scale, residual, valid, trace


def load(width, real):
    if real:
        path = Path("results/precession")
        choice = pd.read_csv(path / "selected/choices.csv").set_index("file")

        def select(name):
            t = pd.read_csv(path / name, float_precision="round_trip")
            return t[t.option == t.file.map(choice.option)].copy()

        raw = select("indices.csv")
        pred = select("measurements.csv")
        r = select("orientations.csv").set_index("file")
        beam = r[["r02", "r12", "r22"]]
        pred["offset"], pred["radius"] = project(
            pred[HKL].values @ reciprocal, beam.loc[pred.file].values
        )
        swap = choice.swap
    else:
        root = (
            Path("results/test_partiality/intermediate")
            if width == 0.00055
            else Path("results")
        )
        path = root / "partiality" / f"{width:.5f}" / "missing"
        raw = pd.read_csv(path / "candidates.csv")
        pred = pd.read_csv(path / "measurements.csv", float_precision="round_trip")
        rms, prior, data = axis_inputs(raw)
        axes, _ = choose_axes(rms, prior, data)
        swap = pd.Series(axes < 0, index=rms.index)
        beam = pd.DataFrame.from_dict(
            {
                name: recover(d[HKL].values @ reciprocal, d.offset.values)
                for name, d in pred.groupby("file")
            },
            orient="index",
        )
    return raw, pred.reset_index(drop=True), swap, beam


def angles(names, b):
    truth = np.array(
        [
            Rotation.random(
                random_state=np.random.default_rng(
                    [seed + 83, int(name.split("_")[-1])]
                )
            ).as_matrix()[:, 2]
            for name in names
        ]
    )
    change = np.linalg.solve(reciprocal, swap_axes(np.eye(3)) @ reciprocal)
    u, _, vt = np.linalg.svd(change)
    dots = [
        abs(np.sum((b @ op.T) * sign * truth, axis=1))
        for op in (np.eye(3), u @ vt)
        for sign in ([1, 1, 1], [1, -1, 1])
    ]
    return np.rad2deg(np.arccos(np.clip(np.max(dots, axis=0), 0, 1)))


def prepare(pred, swap, beam, width):
    f, names = pd.factorize(pred.file)
    initial = beam.loc[names].values
    keys = pred[HKL].to_numpy().copy()
    v = keys @ reciprocal
    changed = pred.file.map(swap).values
    keys[changed] = swap_axes(keys[changed])
    _, ids = np.unique(canonical(keys), axis=0, return_inverse=True)
    mask = (pred.counts > 3 * pred.sigma).values
    folds = split(keys, f)[mask]
    args = (
        v[mask],
        initial,
        f[mask],
        ids.ravel()[mask],
        np.log(pred.counts.values[mask]),
        width,
    )
    return args, folds, names, v, f


def validate(pred, args, folds):
    checks = []
    mask = (pred.counts > 3 * pred.sigma).values
    for fold in range(5):
        hold = folds == fold
        _, _, baseline, _, _ = fit(*args[:-1], None, ~hold, False)
        scores = {}
        for mode in [False, True]:
            _, _, res, valid, _ = fit(*args, ~hold, mode)
            scores[mode] = res
        use = hold & valid
        check = pred.loc[mask, ["file", *HKL]].iloc[use].copy()
        check["scale_only"] = baseline[use]
        check["fixed"] = scores[False][use]
        check["refined"] = scores[True][use]
        check["fold"] = fold
        checks.append(check)
    return pd.concat(checks, verify_integrity=True)


def run(out, width, real):
    raw, pred, swap, beam = load(width, real)
    path = out / (("real" if real else "sim") + f"_{width:.5f}")
    path.mkdir()
    args, folds, names, v, f = prepare(pred, swap, beam, width)
    initial = args[1]
    check = validate(pred, args, folds)
    check.to_csv(path / "validation.csv", index=False)
    b, scale, _, _, trace = fit(*args, np.ones(len(folds), bool))
    pd.DataFrame(trace).to_csv(path / "iterations.csv", index=False)
    directions = pd.DataFrame(
        np.column_stack([initial, b]), columns="x0 y0 z0 x y z".split(), index=names
    )
    directions["scale_log"] = scale
    directions["tilt_deg"] = np.rad2deg(
        np.arccos(np.clip(np.sum(initial * b, axis=1), -1, 1))
    )
    row = dict(
        case=path.name,
        frames=len(names),
        held=len(check),
        mae_scale=check.scale_only.abs().mean(),
        mae_fixed=check.fixed.abs().mean(),
        mae_refined=check.refined.abs().mean(),
        tilt=directions.tilt_deg.median(),
    )
    if not real:
        directions["angle_before"] = angles(names, initial)
        directions["angle_after"] = angles(names, b)
        row.update(
            before=directions.angle_before.median(),
            after=directions.angle_after.median(),
        )
    directions.to_csv(path / "directions.csv", index_label="file")
    p = profile(v, b[f], width)
    gain = np.median(p) / p
    adjusted = pred.assign(counts=pred.counts * gain, sigma=pred.sigma * gain)
    table = merge(raw, adjusted, swap)
    target = path / "shelxt"
    if real:
        target.mkdir()
        write_hkl(table, target)
        row["status"] = run_shelxt(target)
    else:
        cell = crystal()
        ref = ideal_table(cell)
        row.update(
            cc=table["mean"].corr(ref["mean"]),
            status=solve(target, table),
            **inspect(target, cell),
        )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    rows = [
        run(out, w, real)
        for real in (False, True)
        for w in ((0.00055, 0.001, 0.004) if real else (0.00055, 0.00025))
    ]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
