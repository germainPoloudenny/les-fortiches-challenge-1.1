"""Evaluate two hypotheses per frame using damped mean-field updates and family holdouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.diffraction.axes.disambiguation import HKL, axis_inputs, matrix, optimize, weights
from src.diffraction.intensities.merging import CUTS, estimate, hybridize
from src.diffraction.intensities.integration import variants, write_hkl
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import reciprocal, seed
from src.diffraction.validation.holdout import source_data

SOURCE = Path("results/validation")


def mean_field(w, prior, fixed=None):
    """Return E[s] for s=+1 (A) or -1 (B). The probabilities remain uncalibrated."""
    if (
        not np.allclose(w, w.T)
        or np.any(np.diag(w))
        or not np.isfinite(prior).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid interactions")
    degree = np.maximum(1, np.linalg.norm(w, axis=1))
    coupling = 0.75 * w / np.sqrt(np.outer(degree, degree))
    field = 0.5 * prior
    if fixed is None:
        fixed = np.zeros_like(prior)
    if not np.isin(fixed, [-1, 0, 1]).all():
        raise ValueError("Invalid anchor")
    m = np.where(fixed != 0, fixed, np.tanh(field))
    for step in range(1, 1001):
        next_m = 0.5 * (m + np.tanh(field + coupling @ m))
        next_m = np.where(fixed != 0, fixed, next_m)
        if abs(next_m - m).max() < 1e-7:
            return next_m, step
        m = next_m
    raise RuntimeError("Mean-field iteration failed to converge")


def choices(w, prior):
    ref = optimize(w, prior)
    m, steps = mean_field(w, prior)
    hard = np.where(m >= 0, 1, -1)
    return dict(reference=ref, majority=hard, flexible=m), steps


def held_errors(train, test, files, models):
    # Estimate centering without held-out families, using one value per sign and frame.
    centered = train.log_i - train.groupby("file").log_i.transform("median")
    shell = centered.groupby(train.shell).median()
    y = (
        test.log_i
        - test.file.map(train.groupby("file").log_i.median())
        - test.shell.map(shell)
    )
    z = (
        (y.clip(-2, 2) * test.sign)
        .groupby([test.file, test.family])
        .sum(min_count=1)
        .dropna()
        .rename("contrast")
        .reset_index()
    )
    count = z.groupby("family").file.transform("size") - 1
    z = z[count >= 2].copy()
    i = files.get_indexer(z.file)
    for label, m in models.items():
        aligned = z.contrast * m[i]
        # Exclude the target frame from the reference contrast.
        other = (aligned.groupby(z.family).transform("sum") - aligned) / count.loc[
            z.index
        ]
        z[label] = m[i] * other
    return z


def analyze(raw, path):
    rms, prior, data = axis_inputs(raw)
    w = weights(matrix(data, rms.index))
    models, steps = choices(w, prior)
    linked = w.any(axis=1)
    rms["linked"] = linked
    rms["p_B"] = (1 - models["flexible"]) / 2
    rms["iterations"] = steps
    folds = []
    for name in ("reference", "majority"):
        rms[name] = models[name] < 0
        rms[name + "_stable"] = 0
    families = np.random.default_rng(seed).permutation(data.family.unique())
    for fold, subset in enumerate(np.array_split(families, 5)):
        held = data.family.isin(subset)
        training = data[~held]
        fit, _ = choices(weights(matrix(training, rms.index)), prior)
        for label in ("reference", "majority"):
            orientation = fit[label].copy()
            if orientation[linked] @ models[label][linked] < 0:
                orientation *= -1
            rms[label + "_stable"] += (orientation == models[label]).astype(int)
        folds.append(
            held_errors(training, data[held], rms.index, fit).assign(fold=fold)
        )
    errors = pd.concat(folds, ignore_index=True)
    errors.to_csv(path / "predictions.csv", index=False)
    rms.to_csv(path / "choices.csv")
    stats = []
    for label in models:
        diff = errors[label] - errors.contrast
        stats.append(
            dict(
                method=label,
                n=len(diff),
                mae=diff.abs().mean(),
                rmse=np.sqrt(np.mean(diff**2)),
                cc=errors[label].corr(errors.contrast),
            )
        )
    pd.DataFrame(stats).to_csv(path / "validation.csv", index=False)
    print(path, steps, stats, flush=True)
    return rms


def simulation(out):
    rows = []
    for label, source in [
        ("sim613", Path("results/full_positive/missing")),
        (
            "sim299",
            Path("results/test_partiality/intermediate/partiality/0.00055/missing"),
        ),
        ("sim41", Path("results/partiality/0.00025/missing")),
    ]:
        path = out / label
        path.mkdir()
        rms = analyze(pd.read_csv(source / "candidates.csv"), path)
        truth = pd.read_csv(source / "frames.csv").set_index("file").loc[rms.index]
        known = truth.same != truth.swap
        for model in ["reference", "majority"]:
            decision = rms[model]
            correct = np.where(decision, truth.swap, truth.same)
            rows.append(
                dict(
                    case=label,
                    method=model,
                    frames=len(truth),
                    assigned=truth.assigned.sum(),
                    correct=correct.sum() / truth.assigned.sum(),
                    known=known.sum(),
                    axis_correct=(
                        (decision == (truth.swap > truth.same)) & known
                    ).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "simulation.csv", index=False)


def real(out):
    _, raw, pred = source_data(SOURCE)
    rms = analyze(raw, out)
    old = pd.read_csv(SOURCE / "316/choices.csv").set_index("file").loc[rms.index]
    if not (
        old.swap.eq(rms.reference)
        & old.stable.eq(rms.reference_stable)
        & old.linked.eq(rms.linked)
    ).all():
        raise ValueError("Could not reproduce the reference")
    return raw, pred, rms


def mixture(parts, p_b, scales):
    """Merge by probability, using the same scales and uncertainties for both options."""
    if not p_b.between(0, 1).all():
        raise ValueError("Invalid probability")
    rows = []
    for obs, prob in zip(parts, (1 - p_b, p_b), strict=True):
        t = (
            obs.groupby(HKL + ["file"])
            .agg(
                value=("I", "mean"),
                variance=("noise", lambda x: np.sum(x.to_numpy() ** 2) / len(x) ** 2),
            )
            .reset_index()
        )
        factor = t.file.map(scales)
        t["p"] = t.file.map(prob)
        t["value"] *= factor
        t["variance"] *= factor**2
        if not np.isfinite(t[["p", "value", "variance"]]).all().all():
            raise ValueError("Incomplete measurements")
        rows.append(t[t.p > 0])
    data = pd.concat(rows, ignore_index=True)
    data["weighted"] = data.p * data.value
    key = HKL + ["file"]
    # Group alternatives for each frame before estimating the spread.
    data["moment"] = data.p * (data.variance + data.value**2)
    per = data.groupby(key)[["p", "weighted", "moment"]].sum()
    per["I"] = per.weighted / per.p
    per["V"] = (per.moment / per.p - per.I**2).clip(lower=0)

    def total(x):
        return x.groupby(level=HKL).transform("sum")

    center = total(per.weighted) / total(per.p)
    excess = (
        (total(per.p * (per.I - center) ** 2) / (total(per.p) - 1).clip(lower=1))
        - total(per.p * per.V) / total(per.p)
    ).clip(lower=0)
    per["weight"] = per.p / (per.V + excess)
    per["signal"] = per.weight * per.I
    result = per.groupby(level=HKL).agg(
        weight=("weight", "sum"), signal=("signal", "sum"), size=("p", "sum")
    )
    result["mean"] = result.signal / result.weight
    result["sigma"] = 1 / np.sqrt(result.weight)
    return result[["mean", "sigma", "size"]]


def exports(out, raw, pred, rms):
    reference, scales = estimate(variants(raw, pred, rms.reference)["prediction"])
    hard = hybridize(estimate(variants(raw, pred, rms.majority)["prediction"])[0])
    options = [
        variants(raw, pred, pd.Series(flag, index=rms.index))["prediction"]
        for flag in (False, True)
    ]
    tables = {}
    for name, p in [("control", rms.reference.astype(float)), ("flexible", rms.p_B)]:
        tables[name] = mixture(options, p, scales.factor)
    control = tables["control"].reindex(reference.index)
    np.testing.assert_allclose(
        control["mean"], reference.weighted, rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        control.sigma, reference.err_weighted, rtol=1e-7, atol=1e-7
    )
    tables["majority"] = hard[["direct", "err_direct", "size"]].rename(
        columns={"direct": "mean", "err_direct": "sigma"}
    )
    solvers(out, tables, "shelxt.csv")


def targeted(out, raw, pred, rms):
    files, prior, data = axis_inputs(raw)
    if not rms.index.equals(files.index):
        raise ValueError("Inconsistent frame order")
    unstable = rms.linked & (rms.reference_stable < 5)
    fixed = np.where(unstable, 0, np.where(rms.reference, -1, 1))
    m, steps = mean_field(weights(matrix(data, files.index)), prior, fixed)
    p = pd.Series((1 - m) / 2, index=files.index)
    pd.DataFrame(dict(updated=unstable, p_B=p, iterations=steps)).to_csv(
        out / "target.csv"
    )
    _, scales = estimate(variants(raw, pred, rms.reference)["prediction"])
    parts = [
        variants(raw, pred, pd.Series(flag, index=rms.index))["prediction"]
        for flag in (False, True)
    ]
    solvers(out, {"target": mixture(parts, p, scales.factor)}, "shelxt_target.csv")


def solvers(out, tables, filename):
    jobs = []
    rows = []
    with ThreadPoolExecutor(3) as pool:
        for label, table in tables.items():
            q = np.linalg.norm(
                table.index.to_frame(index=False).values @ reciprocal, axis=1
            )
            for resolution, cut in CUTS.items():
                target = out / label / resolution
                target.mkdir(parents=True)
                t = table.loc[q <= cut]
                if not np.isfinite(t.values).all() or (t.sigma <= 0).any():
                    raise ValueError(target)
                write_hkl(t, target)
                jobs.append(pool.submit(run_shelxt, target))
                rows.append(dict(method=label, resolution=resolution, n=len(t)))
        for row, job in zip(rows, jobs):
            row["shelxt"] = job.result()
    pd.DataFrame(rows).to_csv(out / filename, index=False)


def summary(out, rms):
    e = pd.read_csv(out / "predictions.csv")
    unstable = rms.linked & (rms.reference_stable < 5)
    groups = {"ensemble": e, "unstable": e[e.file.isin(rms.index[unstable])]}
    rows = []
    for group, df in groups.items():
        for label in ["reference", "majority", "flexible", "zero"]:
            y = df[label] if label != "zero" else pd.Series(0.0, index=df.index)
            rows.append(
                dict(
                    group=group,
                    method=label,
                    frames=df.file.nunique(),
                    n=len(df),
                    mae=(y - df.contrast).abs().mean(),
                    rmse=np.sqrt(((y - df.contrast) ** 2).mean()),
                    cc=y.corr(df.contrast) if label != "zero" else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    simulation(out)
    raw, pred, rms = real(out)
    summary(out, rms)
    exports(out, raw, pred, rms)
    targeted(out, raw, pred, rms)
