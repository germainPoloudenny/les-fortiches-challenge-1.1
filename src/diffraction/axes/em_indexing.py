"""Choose axes by correlation with a pooled reference that excludes the target frame."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.diffraction.axes.axis_probabilities import held_errors, solvers
from src.diffraction.validation.partiality_control import merge
from src.diffraction.axes.disambiguation import HKL, axis_inputs, contrasts, matrix, optimize, weights
from src.diffraction.validation.simulation import seed
from src.diffraction.structure.reflections import canonical, swap_axes
from src.diffraction.validation.holdout import source_data

ROOT = Path("results")
CASES = {
    "sim613": ROOT / "full_positive/missing",
    "sim299": ROOT / "test_partiality/intermediate/partiality/0.00055/missing",
    "sim41": ROOT / "partiality/0.00025/missing",
}


def family_keys(df):
    # contrasts numbers the keys separately for each source.
    a = canonical(df[HKL].to_numpy())
    return np.unique(np.vstack([a, canonical(swap_axes(a))]), axis=0)


def sources(raw, pred):
    rms, prior, peaks = axis_inputs(raw)
    strong = pred[pred.counts > 3 * pred.sigma]
    integrated = contrasts(strong)
    first, second = family_keys(raw), family_keys(strong)
    mapping = {tuple(key): i for i, key in enumerate(first)}
    ids = [mapping.setdefault(tuple(key), len(mapping)) for key in second]
    integrated["family"] = np.asarray(ids)[integrated.family]
    return rms.index, prior, {"peaks": peaks, "integration": integrated}


def folds(peaks, integrated):
    # Reproduce the original five folds and distribute new families among them.
    rng = np.random.default_rng(seed)
    base = rng.permutation(peaks.family.unique())
    extra = rng.permutation(np.setdiff1d(integrated.family.unique(), base))
    return [
        np.r_[a, b] for a, b in zip(np.array_split(base, 5), np.array_split(extra, 5))
    ]


class Collective:
    def __init__(self, data, files):
        self.n = len(files)
        self.f = files.get_indexer(data.file)
        if (self.f < 0).any() or data.duplicated(["file", "family", "sign"]).any():
            raise ValueError("Ambiguous measurements")
        self.y = (
            (data.log_i - data.groupby("file").log_i.transform("median"))
            .clip(-2, 2)
            .to_numpy()
        )
        fam = pd.factorize(data.family)[0]
        self.k = 2 * fam + (data.sign.to_numpy() < 0).astype(int)
        # The other reflection in the family may occur in the same frame.
        code = self.k * self.n + self.f
        self.twin = pd.Index(code).get_indexer((self.k ^ 1) * self.n + self.f)
        self.size = 2 * (fam.max() + 1)

    def targets(self, axes):
        assigned = self.k ^ (axes[self.f] < 0).astype(int)
        counts = np.bincount(assigned, minlength=self.size)
        sums = np.bincount(assigned, weights=self.y, minlength=self.size)
        n = counts[assigned] - 1
        twin = self.twin >= 0
        m = counts[assigned ^ 1] - twin
        same = (sums[assigned] - self.y) / np.maximum(n, 1)
        other = (
            sums[assigned ^ 1] - np.where(twin, self.y[self.twin], 0)
        ) / np.maximum(m, 1)
        is_a = axes[self.f] > 0
        return (
            np.where(is_a, same, other),
            np.where(is_a, other, same),
            (n >= 2) & (m >= 2),
        )

    def scores(self, s):
        a, b, ok = self.targets(s)
        f = self.f[ok]
        y = self.y[ok]

        def total(x):
            return np.bincount(f, weights=x, minlength=self.n)

        n = np.bincount(f, minlength=self.n)
        y = y - (total(y) / np.maximum(1, n))[f]
        sy = total(y * y)

        def corr(v):
            x = v[ok]
            x = x - (total(x) / np.maximum(1, n))[f]
            den = np.sqrt(total(x * x) * sy)
            return np.divide(
                total(x * y), den, out=np.zeros(self.n), where=den > 1e-10
            ), den

        ca, da = corr(a)
        cb, db = corr(b)
        valid = (n >= 4) & (da > 1e-10) & (db > 1e-10)
        return np.where(valid, ca - cb, 0), np.where(valid, n, 0)


def iterate(model, prior, initial, limit=120):
    s = initial.copy()
    smooth = np.zeros(len(s))
    best = -np.inf
    rng = np.random.default_rng(seed + 302)
    converged = False
    for step in range(1, limit + 1):
        diff, n = model.scores(s)
        field = diff * np.sqrt(n) + 0.25 * prior
        score = s @ field
        if score > best:
            chosen = s.copy()
            best = score
        smooth = 0.5 * smooth + 0.5 * field
        update = np.where(smooth >= 0, 1, -1)
        if np.array_equal(update, s) and np.array_equal(np.where(field >= 0, 1, -1), s):
            chosen = s.copy()
            converged = True
            break
        if step > 40:
            # Stagger sign flips to reduce two-state cycles.
            update = np.where(rng.random(len(s)) < 0.4, update, s)
        s = update
    return chosen, dict(iterations=step, score=best, converged=converged)


def fit(data, files, prior):
    pair = optimize(weights(matrix(data, files)), prior)
    model = Collective(data, files)
    rng = np.random.default_rng(seed + 301)
    starts = [np.where(prior >= 0, 1, -1), pair] + [
        rng.choice([-1, 1], len(files)) for _ in range(6)
    ]
    runs = []
    for i, start in enumerate(starts):
        s, record = iterate(model, prior, start)
        if prior @ s < 0:
            s = -s
        diff, n = model.scores(s)
        s[n == 0] = np.where(prior[n == 0] >= 0, 1, -1)
        diff, n = model.scores(s)
        record["fixed"] = np.array_equal(
            s, np.where(diff * np.sqrt(n) + 0.25 * prior >= 0, 1, -1)
        )
        record.update(
            start=i,
            score=s @ (diff * np.sqrt(n) + 0.25 * prior),
            supported=(n > 0).sum(),
        )
        runs.append((s, record))
    best, meta = max(runs, key=lambda r: (r[1]["fixed"], r[1]["score"]))
    for s, record in runs:
        record.update(
            selected=record is meta,
            agreement=max(np.mean(best == s), np.mean(best != s)),
        )
    return pair, best, [r for _, r in runs]


def compare(task):
    name, source, files, prior, df, fold, held = task
    pair, em, records = fit(df[~df.family.isin(held)], files, prior)
    return name, source, fold, pair, em, records


def load_case(name):
    if name == "real":
        return source_data(ROOT / "validation")[1:]
    return tuple(
        pd.read_csv(CASES[name] / file, float_precision="round_trip")
        for file in ("candidates.csv", "measurements.csv")
    )


def compute(out):
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for name in [*CASES, "real"]:
        files, prior, src = sources(*load_case(name))
        parts = folds(*src.values()) if name == "real" else []
        for source, df in src.items():
            for fold, held in enumerate([[], *parts], -1):
                jobs.append((name, source, files, prior, df, fold, held))
    with ProcessPoolExecutor(8) as pool:
        for task, result in zip(jobs, pool.map(compare, jobs)):
            name, source, fold, pair, em, records = result
            folder = out / name / source
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(dict(pair=pair, em=em), index=task[2]).to_csv(
                folder / f"axes_{fold}.csv", index_label="file"
            )
            pd.DataFrame(records).to_csv(folder / f"starts_{fold}.csv", index=False)
            print(name, source, fold, (pair != em).sum(), flush=True)


def read_axes(path, files, fold=-1):
    return {
        f"{method}_{source}": s.loc[files].to_numpy()
        for source in ("peaks", "integration")
        for method, s in pd.read_csv(
            path / source / f"axes_{fold}.csv", index_col="file"
        ).items()
    }


def analyze(out):
    rows = []
    for name in CASES:
        truth = (
            pd.read_csv(CASES[name] / "frames.csv")
            .query("assigned>0")
            .set_index("file")
        )
        for method, s in read_axes(out / name, truth.index).items():
            known = truth.same != truth.swap
            rows.append(
                dict(
                    case=name,
                    method=method,
                    frames=len(truth),
                    known=known.sum(),
                    axis_correct=((s < 0) == (truth.swap > truth.same))[known].sum(),
                    correct=np.where(s < 0, truth.swap, truth.same).sum()
                    / truth.assigned.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "simulation.csv", index=False)
    raw, pred = load_case("real")
    files, _, src = sources(raw, pred)
    full = read_axes(out / "real", files)
    old = pd.read_csv(ROOT / "validation/316/choices.csv", index_col="file").loc[files]
    np.testing.assert_array_equal(full["pair_peaks"] < 0, old.swap)
    linked = old.linked.to_numpy()
    choice = pd.DataFrame(index=files)
    for k, s in full.items():
        choice[k] = s < 0
        choice[k + "_stable"] = 0
    predictions = []
    for fold, held in enumerate(folds(*src.values())):
        fitted = read_axes(out / "real", files, fold)
        for k, s in fitted.items():
            sign = -1 if s[linked] @ full[k][linked] < 0 else 1
            choice[k + "_stable"] += (sign * s == full[k]).astype(int)
        data = src["peaks"]
        mask = data.family.isin(held)
        predictions.append(
            held_errors(data[~mask], data[mask], files, fitted).assign(fold=fold)
        )
    np.testing.assert_array_equal(choice.pair_peaks_stable, old.stable)
    choice.to_csv(out / "choices.csv")
    e = pd.concat(predictions, ignore_index=True)
    ref = pd.read_csv(ROOT / "axis_probabilities/predictions.csv")
    pd.testing.assert_frame_equal(
        e[["file", "family", "fold"]], ref[["file", "family", "fold"]]
    )
    np.testing.assert_allclose(e.pair_peaks, ref.reference, atol=1e-10)
    e["zero"] = 0.0
    e.to_csv(out / "predictions.csv", index=False)
    unstable = old.index[old.linked & (old.stable < 5)]
    rows = []
    for group, g in [("ensemble", e), ("unstable", e[e.file.isin(unstable)])]:
        for k in [*full, "zero"]:
            diff = g[k] - g.contrast
            row = dict(
                group=group,
                method=k,
                n=len(g),
                mae=diff.abs().mean(),
                rmse=np.sqrt((diff**2).mean()),
            )
            if k != "zero":
                idx = old.index[old.linked] if group == "ensemble" else unstable
                row.update(
                    cc=g[k].corr(g.contrast),
                    stable=(choice.loc[idx, k + "_stable"] == 5).sum(),
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    tables = {k: merge(raw, pred, choice[k]) for k in full if k != "pair_peaks"}
    solvers(out, tables, "shelxt.csv")


def integrated_check(out):
    files, _, src = sources(*load_case("real"))
    data = src["integration"]
    tests = []
    for fold, held in enumerate(folds(*src.values())):
        fitted = read_axes(out / "real", files, fold)
        mask = data.family.isin(held)
        tests.append(
            held_errors(data[~mask], data[mask], files, fitted).assign(fold=fold)
        )
    e = pd.concat(tests, ignore_index=True)
    e["zero"] = 0.0
    e.to_csv(out / "predictions_integration.csv", index=False)
    rows = []
    for label in [*fitted, "zero"]:
        diff = e[label] - e.contrast
        rows.append(
            dict(
                method=label,
                n=len(e),
                mae=diff.abs().mean(),
                rmse=np.sqrt((diff**2).mean()),
                cc=e[label].corr(e.contrast) if label != "zero" else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(out / "validation_integration.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    compute(path)
    analyze(path)
    integrated_check(path)
