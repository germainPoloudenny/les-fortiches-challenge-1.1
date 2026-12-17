"""Merge predicted intensities using the same estimator for each half and for export."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from scipy.stats import kendalltau

from src.diffraction.validation.cc_half import load_case, split, pearson
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.intensities.integration import variants, write_hkl
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import reciprocal
from src.diffraction.structure.reflections import frame_means

SOURCE = Path("results/integration_v2/measurements.csv")
CUTS = {"all": 1.15, "1A": 1.0, "1.2A": 1 / 1.2}


def inputs():
    raw, archive, _ = load_case("multi_12")
    pred = pd.read_csv(SOURCE, float_precision="round_trip")
    if (
        set(pred.file) != set(archive.index)
        or not np.isfinite(pred.sigma).all()
        or (pred.sigma <= 0).any()
    ):
        raise ValueError("Incompatible measurements or uncertainties")
    return raw, archive, pred


def scale_factors(data):
    # Fit multiplicative ratios only to clearly positive signals.
    files = data.file.unique()
    strong = data[data.I > 3 * data.noise].copy()
    strong = strong[strong.groupby(HKL).file.transform("size") >= 3]
    if strong.empty:
        raise ValueError("No common reflection is strong enough")
    log_i = np.log(strong.I)
    factors = pd.Series(0.0, index=files)
    support = strong.groupby("file").size().reindex(files, fill_value=0)
    # Four pseudo-observations at the initial scale stabilize poorly connected frames.
    for _ in range(12):
        corrected = log_i + strong.file.map(factors)
        target = corrected.groupby([strong[k] for k in HKL]).transform("median")
        step = (
            (target - log_i).groupby(strong.file).median().reindex(files, fill_value=0)
        )
        step = step * support / (support + 4)
        if (step - factors).abs().max() < 1e-5:
            factors = step
            break
        factors = step
    return pd.DataFrame(dict(factor=np.exp(factors), support=support))


def serialmerge(values, files, ids, means):
    # Smeets & Wan (2017), equations 2, 4 and 5.
    n = len(means)
    votes = np.zeros((n, n))
    counts = np.zeros((n, n), dtype=np.int32)
    order = np.argsort(files, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(files[order])) + 1):
        v = values[group]
        ix = np.ix_(ids[group], ids[group])
        votes[ix] += np.sign(v[:, None] - v)
        counts[ix] += 1
    np.divide(votes, counts, out=votes, where=counts > 0)
    np.fill_diagonal(votes, 1.0)
    # On vectors orthogonal to 1, the constant term of S shifts only the eigenvalues.
    # Move the constant mode above the spectrum.
    lap = -(votes @ votes.T)
    lap.flat[:: n + 1] -= lap.sum(axis=1)
    lap += 2 * n
    _, vectors = eigsh(lap, k=1, which="SA", v0=np.linspace(-1, 1, n), tol=1e-8)
    rank = vectors[:, 0]
    tau = kendalltau(rank, means).statistic
    if not np.isfinite(tau):
        raise ValueError("Could not determine the ranking")
    if tau < 0:
        rank = -rank
    result = np.empty(n)
    result[np.argsort(rank)] = np.sort(means)
    return result


def estimate(obs):
    frames = frame_means(obs)
    noise = (
        obs.noise.pow(2).groupby([obs[k] for k in HKL + ["file"]]).agg(["sum", "size"])
    )
    data = frames.to_frame("I")
    data["noise"] = np.sqrt(noise["sum"]) / noise["size"]
    data = data.reset_index()
    scales = scale_factors(data)
    files = pd.factorize(data.file)[0]
    ids, index = pd.factorize(pd.MultiIndex.from_frame(data[HKL]))
    scale = data.file.map(scales.factor).to_numpy()
    values = data.I.to_numpy()
    idx = pd.MultiIndex.from_tuples(index, names=HKL)
    table = frames.groupby(level=HKL).agg(["mean", "std", "size"]).reindex(idx)
    table["q"] = np.linalg.norm(idx.to_frame(index=False).values @ reciprocal, axis=1)
    table["reference"] = table.pop("mean")
    values = values * scale
    variance = (data.noise.to_numpy() * scale) ** 2

    def total(x):
        return np.bincount(ids, weights=x)

    n = table["size"].to_numpy()
    means = total(values) / n
    table["average"] = means
    table["sample_median"] = pd.Series(values).groupby(ids).median().to_numpy()
    # Estimate random effects from the excess variance after removing local noise.
    scatter = total((values - means[ids]) ** 2) / np.maximum(1, n - 1)
    excess = np.maximum(0, scatter - total(variance) / n)
    weights = 1 / (variance + excess[ids])
    table["weighted"] = total(values * weights) / total(weights)
    table["serialmerge"] = serialmerge(values, files, ids, means)
    table["err_weighted"] = 1 / np.sqrt(total(weights))
    table["err_average"] = np.sqrt((excess + total(variance) / n) / n)
    # Approximate the spread of ranks and medians using the same empirical estimate.
    table["err_sample_median"] = table.err_average
    table["err_serialmerge"] = table.err_average
    floor = table["std"].groupby(np.floor(table.q * 4)).transform("median")
    table["err_reference"] = table["std"].fillna(floor).clip(lower=0.01) / np.sqrt(n)
    return table, scales


METHODS = ["reference", "average", "sample_median", "weighted", "serialmerge"]


HYBRIDS = ["direct", "ranks"]


def hybridize(table):
    """Both variants retain the same observations at d >= 1.2 Å."""
    result = table.copy()
    high = table.q > CUTS["1.2A"]
    for prefix in ("", "err_"):
        result[prefix + "direct"] = table[prefix + "weighted"].where(
            ~high, table[prefix + "serialmerge"]
        )
        result[prefix + "ranks"] = table[prefix + "weighted"]
    # Preserve the distribution and the uncertainty associated with each value.
    for mask in (high & (table.q < 1), table.q >= 1):
        block = table.loc[mask]
        target = block.serialmerge.sort_values(kind="stable").index
        ordered = block.sort_values("weighted", kind="stable")
        result.loc[target, ["ranks", "err_ranks"]] = ordered[
            ["weighted", "err_weighted"]
        ].to_numpy()
    return result


def half(raw, pred, files):
    subset = raw[raw.file.isin(files)]
    rms, prior, data = axis_inputs(subset)
    choices, _ = choose_axes(rms, prior, data)
    parts = variants(
        subset, pred[pred.file.isin(files)], pd.Series(choices < 0, index=rms.index)
    )
    return estimate(parts["prediction"])[0], pd.MultiIndex.from_frame(
        parts["reference"][HKL]
    ).unique()


def batch(trials, hybrid=False):
    raw, archive, pred = inputs()
    rows = []
    for trial in trials:
        (a, ra), (b, rb) = [
            half(raw, pred, files) for files in split(archive.index, trial)
        ]
        if hybrid:
            a, b = hybridize(a), hybridize(b)
        common = a.index.intersection(b.index)
        for scope, keys in [
            ("all", common),
            ("intersection", common.intersection(ra).intersection(rb)),
        ]:
            x, y = a.loc[keys], b.loc[keys]
            for label, mask in [
                ("total", x.q > 0),
                ("1A", x.q <= 1),
                ("1.2A", x.q <= 1 / 1.2),
                ("1<d<1.2", (x.q > 1 / 1.2) & (x.q < 1)),
                ("d<=1", x.q >= 1),
            ]:
                for method in (
                    ["weighted", "serialmerge", *HYBRIDS] if hybrid else METHODS
                ):
                    cc = pearson(x.loc[mask, method].values, y.loc[mask, method].values)
                    rows.append(
                        dict(
                            trial=trial,
                            scope=scope,
                            shell=label,
                            method=method,
                            common=int(mask.sum()),
                            cc=cc,
                        )
                    )
    return rows


def solve_all(out, hybrid=False):
    raw, archive, pred = inputs()
    parts = variants(raw, pred, archive)
    table, factors = estimate(parts["prediction"])
    if hybrid:
        table = hybridize(table)
    factors.to_csv(out / "scales.csv", index_label="file")
    table.to_csv(out / "intensities.csv")
    runs = []
    with ThreadPoolExecutor(3) as pool:
        for method in HYBRIDS if hybrid else METHODS:
            for label, cut in CUTS.items():
                if hybrid and label == "1.2A":
                    continue
                target = out / method / label
                target.mkdir(parents=True)
                selected = table.loc[
                    table.q <= cut, [method, "err_" + method, "size"]
                ].copy()
                selected.columns = ["mean", "sigma", "size"]
                if (
                    not np.isfinite(selected.values).all()
                    or (selected.sigma <= 0).any()
                ):
                    raise ValueError(target)
                write_hkl(selected, target)
                runs.append(
                    (method, label, len(selected), pool.submit(run_shelxt, target))
                )
        records = [
            dict(method=m, limit=k, unique=n, status=job.result())
            for m, k, n, job in runs
        ]
    pd.DataFrame(records).to_csv(out / "shelxt.csv", index=False)


def main(out, hybrid=False):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(9) as pool:
        start = 100 if hybrid else 0
        jobs = [
            pool.submit(batch, range(i, i + 5), hybrid)
            for i in range(start, start + 100, 5)
        ]
        solve_all(out, hybrid)
        results = pd.DataFrame([r for job in jobs for r in job.result()])
    results.to_csv(out / "splits.csv", index=False)
    summary = results.groupby(["scope", "shell", "method"]).agg(
        n=("cc", "count"),
        common=("common", "median"),
        cc_half=("cc", "median"),
        p05=("cc", lambda x: x.quantile(0.05)),
        p95=("cc", lambda x: x.quantile(0.95)),
    )
    summary.to_csv(out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    main(args.output, args.hybrid)
