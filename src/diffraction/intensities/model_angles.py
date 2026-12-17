"""Fit two tilt angles to intensities measured with fixed apertures."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from src.diffraction.axes.model_axes import (
    HKL,
    SOURCE,
    family,
    load_case,
    predict,
    read,
    refined,
    swap_axes,
)
from src.diffraction.intensities.refinement import profile
from src.diffraction.validation.simulation import reciprocal

ROOT = Path("results")
VOTES = ROOT / "votes_structure"
COLS = [f"r{i}{j}" for i, j in np.ndindex(3, 3)]


def rotations(pred, files):
    tab = pd.read_csv(
        ROOT / "precession/orientations.csv", float_precision="round_trip"
    )
    sel = (
        tab[tab.option.isin(pred.option)]
        .set_index("file", verify_integrity=True)
        .loc[files]
    )
    r = sel[COLS].values.reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-8)
    return r


def grid():
    # Apply two rotations in detector coordinates with fixed azimuth.
    offsets = (
        np.array(
            [
                (i, j, 0)
                for i in range(-3, 4)
                for j in range(-3, 4)
                if i * i + j * j <= 9
            ]
        )
        * 0.001
    )
    offsets = offsets[np.argsort(np.linalg.norm(offsets, axis=1), kind="stable")]
    return offsets, Rotation.from_rotvec(offsets).as_matrix()


def profiles(h, r, f, turns, width):
    v = h @ reciprocal
    return np.array([profile(v, (r @ turn)[f, :, 2], width) for turn in turns])


def fit(y, intensity, f, train, profiles, offsets, *, regularize=True):
    # Fit a scale per frame using training intensities alone.
    n = f.max() + 1

    def sums(x):
        return np.bincount(f, weights=np.where(train, x, 0.0), minlength=n)

    if np.any(sums(intensity) <= 0):
        raise ValueError("Could not determine the scale")
    penalties = np.sum(offsets**2, axis=1) / 0.0015**2
    if not regularize:
        penalties.fill(0)
    costs = []
    scales = []
    for p in profiles:
        a = intensity * p
        scale = np.log(np.maximum(sums(np.sinh(np.clip(y, 0, 4))), 1.0) / sums(a))
        for _ in range(8):
            signal = a * np.exp(scale[f])
            residual = y - np.arcsinh(signal)
            jac = signal / np.hypot(signal, 1)
            w = 1 / np.hypot(1, residual)
            scale += np.clip(
                sums(residual * jac * w) / (sums(jac * jac * w) + 0.01), -1, 1
            )
        err = y - np.arcsinh(a * np.exp(scale[f]))
        costs.append(sums(2 * (np.hypot(1, err) - 1)))
        scales.append(scale)
    idx = np.argmin(np.asarray(costs) + penalties[:, None], axis=0)
    scales = np.array(scales)

    def prediction(i):
        return np.arcsinh(
            intensity
            * profiles[i[f], np.arange(len(f))]
            * np.exp(scales[i, np.arange(n)][f])
        )

    return idx, prediction(np.zeros(n, dtype=int)), prediction(idx)


def experiment(out):
    out.mkdir(parents=True)
    _, pred = load_case("real")
    pred = pred.reset_index(drop=True)
    files = pd.Index(sorted(pred.file.unique()), name="file")
    f = files.get_indexer(pred.file)
    h = pred[HKL].to_numpy()
    r = rotations(pred, files)
    offsets, turns = grid()
    y = np.arcsinh(pred.counts.values / pred.sigma.values)
    votes = pd.read_csv(VOTES / "votes.csv")
    keys = family(pred)
    cases = []
    excluded = []
    cell = read(SOURCE / "monoclinic_a.res")[0]
    for fold, tab in votes.groupby("fold"):
        held = np.isin(
            keys, pd.read_csv(ROOT / f"model_axes/fold{fold}/held_out.csv").family
        )
        if tab.status.eq("no_group").all():
            excluded.append(dict(fold=fold, n=held.sum(), reason="no_group"))
            continue
        if not tab.status.eq("ok").all():
            raise ValueError(fold)
        swap = tab.set_index("file").loc[files, "alt"].values < 0
        cases.append((fold, held, swap, VOTES / f"fold{fold}/electrons"))
    pd.DataFrame(excluded).to_csv(out / "exclusions.csv", index=False)
    swap = (
        pd.read_csv(VOTES / "images.csv", index_col="file")
        .loc[files, "proposal"]
        .values
    )
    cases.append((-1, np.zeros(len(y), bool), swap, ROOT / "axis_remerge/electrons"))
    rows = []
    for width in (0.001, 0.004):
        folder = out / f"{width:.3f}"
        folder.mkdir()
        # Keep the integration positions and geometry in basis A.
        # Swap axes when indexing the calculated intensities.
        p = profiles(h, r, f, turns, width)
        records = []
        angles = []
        for fold, held, swap, path in cases:
            indices = np.where(swap[f, None], h, swap_axes(h))
            intensity = predict(indices, cell, *refined(path)) / pred.sigma.values
            idx, fixed, tilted = fit(y, intensity, f, ~held, p, offsets)
            angle = np.rad2deg(np.linalg.norm(offsets[idx], axis=1))
            if fold < 0:
                table = pd.DataFrame(
                    (r @ turns[idx]).reshape(-1, 9), columns=COLS, index=files
                )
                table["angle_deg"] = angle
                table["swap"] = swap
                table[["rx_mrad", "ry_mrad"]] = offsets[idx, :2] * 1000
                table.to_csv(folder / "orientations.csv")
                np.savez_compressed(
                    folder / "profiles.npz",
                    fixed=p[0],
                    tilted=p[idx[f], np.arange(len(f))],
                    h=h,
                    files=pred.file.to_numpy(str),
                )
                print(width, "full", np.median(angle), sum(idx > 0), flush=True)
                continue
            _, uniform, _ = fit(
                y, intensity, f, ~held, np.ones((1, len(y))), offsets[:1]
            )
            rec = pred.loc[held, ["file", *HKL]].copy()
            rec["fold"] = fold
            rec["obs"] = y[held]
            rec["uniform"] = uniform[held]
            rec["fixed"] = fixed[held]
            rec["tilted"] = tilted[held]
            records.append(rec)
            angles.append(
                pd.DataFrame(
                    dict(file=files, fold=fold, rx=offsets[idx, 0], ry=offsets[idx, 1])
                )
            )
            print(width, fold, len(rec), flush=True)
        df = pd.concat(records)
        if not df.index.is_unique or len(df) + sum(a["n"] for a in excluded) != len(
            pred
        ):
            raise ValueError("Inconsistent split")
        df.to_csv(folder / "predictions.csv", index=False)
        pd.concat(angles).to_csv(folder / "angles.csv", index=False)
        for tag, group in [("all", df), *df.groupby("fold")]:
            for col in ["uniform", "fixed", "tilted"]:
                err = (group.obs - group[col]).abs()
                rows.append(
                    dict(
                        width=width,
                        fold=tag,
                        model=col,
                        n=len(group),
                        mae=err.mean(),
                        mae_file=err.groupby(group.file).mean().mean(),
                        cc=group.obs.corr(group[col]),
                    )
                )
        pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args().output)
