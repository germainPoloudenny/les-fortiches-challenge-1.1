"""Choose axes jointly by comparing intensities across frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from src.diffraction.validation import simulation as sim
from src.diffraction.structure.reflections import canonical, merge, swap_axes

HKL = ["h", "k", "l"]


def alternatives(df):
    if (
        df.empty
        or df.file.isna().any()
        or not np.isfinite(df[HKL + ["counts", "rms_A", "rms_B"]]).all().all()
    ):
        raise ValueError("Incomplete candidates")
    if (
        (df.counts <= 0).any()
        or (df[HKL] % 1 != 0).any().any()
        or (df[["rms_A", "rms_B"]] < 0).any().any()
    ):
        raise ValueError("Invalid intensities, indices or residuals")
    if (df.groupby("file")[["rms_A", "rms_B"]].nunique() != 1).any().any():
        raise ValueError("Inconsistent residuals within a frame")
    df = df.copy()
    df[["h_B", "k_B", "l_B"]] = swap_axes(df[HKL].to_numpy())
    return df


def contrasts(df):
    # Use one column per unordered pair of interchangeable reflections.
    a = canonical(df[HKL].to_numpy())
    b = canonical(swap_axes(a))
    keys, ids = np.unique(np.vstack([a, b]), axis=0, return_inverse=True)
    i, j = np.split(ids.ravel(), 2)
    q = np.linalg.norm(keys @ sim.reciprocal, axis=1)
    data = pd.DataFrame(
        dict(
            file=df.file,
            family=np.minimum(i, j),
            sign=np.sign(j - i),
            log_i=np.log(df.counts),
            shell=np.floor(5 * (q[i] + q[j])),
        )
    )
    data = data[(i != j) & (np.maximum(q[i], q[j]) < 1.15)]
    # Count each reflection once per frame, even for two opposite spots.
    return data.groupby(
        ["file", "family", "sign", "shell"], as_index=False
    ).log_i.median()


def matrix(data, files):
    x = data.log_i - data.groupby("file").log_i.transform("median")
    x -= x.groupby(data.shell).transform("median")
    signed = x.clip(-2, 2) * data.sign
    return (
        signed.groupby([data.file, data.family])
        .sum()
        .unstack()
        .reindex(files)
        .fillna(0)
        .to_numpy()
    )


def weights(x):
    w = x @ x.T
    np.fill_diagonal(w, 0)
    return w


def optimize(w, prior):
    # Maximize s'Ws/2 + prior's by flipping one sign at a time.
    rng = np.random.default_rng(sim.seed)
    best = np.where(prior >= 0, 1, -1)
    score = -np.inf
    for start in range(12):
        s = best.copy() if start == 0 else rng.choice([-1, 1], len(prior))
        while True:
            gain = -2 * s * (np.einsum("ij,j->i", w, s) + prior)
            k = gain.argmax()
            if gain[k] > 1e-10:
                s[k] *= -1
            elif prior @ s < -1e-10:
                # Flipping all signs preserves agreement across frames.
                # Reassess each assignment using the geometric term.
                s *= -1
            else:
                break
        isolated = ~w.any(axis=1)
        s[isolated] = np.where(prior[isolated] >= 0, 1, -1)
        value = s @ w @ s / 2 + prior @ s
        if value > score:
            best, score = s, value
    return best


def axis_inputs(df):
    rms = df.groupby("file")[["rms_A", "rms_B"]].first()
    prior = ((rms.rms_B - rms.rms_A) / 0.05).clip(-2, 2).to_numpy()
    return rms, prior, contrasts(df)


def choose_axes(rms, prior, data):
    w = weights(matrix(data, rms.index))
    return optimize(w, prior), w


def solve(df):
    rms, prior, data = axis_inputs(df)
    local = np.where(prior >= 0, 1, -1)
    families = np.random.default_rng(sim.seed).permutation(data.family.unique())
    if len(families) < 5:
        raise ValueError("Too few families for five folds")
    folds = []
    predictions = []
    for group in np.array_split(families, 5):
        held = data.family.isin(group)
        train = weights(matrix(data[~held], rms.index))
        test = weights(matrix(data[held], rms.index))
        predicted = optimize(train, prior)
        predictions.append(predicted)
        folds.append(
            dict(
                families=len(group),
                weight=float(np.abs(test).sum() / 2),
                geometric=float(local @ test @ local / 2),
                collective=float(predicted @ test @ predicted / 2),
            )
        )
    chosen, w = choose_axes(rms, prior, data)
    rms["geometric_B"] = local < 0
    rms["collective_B"] = chosen < 0
    rms["stable_folds"] = (np.array(predictions) == chosen).sum(axis=0)
    rms["neighbors"] = np.count_nonzero(w, axis=1)
    rms["margin"] = chosen * (w @ chosen + prior)
    return rms, dict(
        frames=len(rms),
        changed=int(sum(local != chosen)),
        isolated=int(sum(rms.neighbors == 0)),
        held_out=folds,
        **{k: sum(f[k] for f in folds) for k in ("geometric", "collective")},
    )


def synthetic(n=227):
    # Generate reproducible synthetic intensities without an atomic model.
    rng = np.random.default_rng(sim.seed)
    _, ids = np.unique(canonical(sim.indices), axis=0, return_inverse=True)
    intensity = rng.normal(size=ids.max() + 1)[ids.ravel()]
    rows, truth = [], {}
    for rotation in Rotation.random(3 * n, random_state=rng).as_matrix():
        q = sim.vectors @ rotation
        offset = q[:, 2] * np.cos(sim.precession) + sim.wavelength * sim.radius**2 / 2
        mask = (
            (sim.radius >= 0.1)
            & (sim.radius <= 0.8)
            & (
                abs(offset)
                <= np.linalg.norm(q[:, :2], axis=1) * np.sin(sim.precession) + 0.001
            )
        )
        if mask.sum() < 12:
            continue
        name = f"sim_{len(rows):04d}"
        hkl = sim.indices[mask]
        true = q[mask] / sim.calibration
        other = sim.alternative[mask] @ rotation / sim.calibration
        observed = true[:, :2] + rng.normal(0, 1, (len(true), 2))
        observed -= observed.mean(axis=0)
        errors = [
            np.linalg.norm(sim.fit(p - p.mean(axis=0), observed)) / np.sqrt(len(p))
            for p in (true, other)
        ]
        truth[name] = bool(rng.integers(2))
        if truth[name]:
            hkl = swap_axes(hkl)
            errors.reverse()
        counts = np.exp(
            7 + rng.normal() + intensity[mask] + rng.normal(0, 0.5, len(hkl))
        )
        rows.append(
            pd.DataFrame(hkl, columns=HKL).assign(
                file=name, counts=counts, rms_A=errors[0], rms_B=errors[1]
            )
        )
        if len(rows) == n:
            return pd.concat(rows, ignore_index=True), pd.Series(truth)
    raise RuntimeError("Too few simulated orientations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path("results/initial/candidates.csv")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    df = alternatives(pd.read_csv(args.input))
    df.to_csv(out / "alternatives.csv", index=False)
    sim_df, truth = synthetic()
    sim_choices, simulation = solve(sim_df)
    sim_choices["true_B"] = truth
    sim_choices.to_csv(out / "simulation.csv")
    for mode in ("geometric", "collective"):
        simulation[mode + "_correct"] = int((sim_choices[mode + "_B"] == truth).sum())
    selected = df[df.groupby("file").file.transform("size") >= 12]
    choices, real = solve(selected)
    choices.to_csv(out / "choices.csv")
    baseline = out / "geometry"
    baseline.mkdir()
    report = dict(seed=sim.seed, simulation=simulation, experimental=real)
    for mode, path in [("geometric", baseline), ("collective", out)]:
        swap = selected.file.map(choices[mode + "_B"])
        report[mode] = merge(selected, swap, path)
    result = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
