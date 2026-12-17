"""Check refinement under precession and select orientations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from src.diffraction.indexing.multi_index import real_tasks, refine_joint, search
from src.diffraction.indexing.indexing import assignments
from src.diffraction.validation.simulation import calibration, seed
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes, optimize, matrix, weights
from src.diffraction.structure.reflections import canonical, swap_axes
from src.diffraction.validation.indexing_control import patterns, measure
from src.diffraction.intensities.integration import BASE, variants, write_hkl, extract
from src.diffraction.intensities.merging import inputs, estimate, hybridize, CUTS, split, pearson
from src.diffraction.validation.thresholds import run_shelxt

COLS = ["file", *HKL, "counts", "error_px", "rms_A", "rms_B", "option"]


def refit(task):
    item, records = task
    name, points, _ = item
    options = []
    rows = []
    for o in records:
        rank = int(o["rank"])
        key = f"{name}:{rank}"
        rotation = np.array([[o[f"r{i}{j}"] for j in range(3)] for i in range(3)])
        fit = refine_joint(
            rotation,
            points,
            cone=True,
            center=np.array([o["dx"], o["dy"]]),
            scale=calibration / o["calibration"],
        )
        record = dict(
            file=name,
            option=key,
            rank=rank,
            original_spots=o["spots"],
            original_score=o["score"],
        )
        if fit is None:
            options.append(dict(**record, status="below_8"))
            continue
        score, solution, center, scale = fit
        hkl, good, residual, r = solution
        status = "eligible" if good.sum() >= 12 else "below_12"
        options.append(
            dict(
                **record,
                status=status,
                score=score,
                spots=int(good.sum()),
                dx=center[0],
                dy=center[1],
                calibration=calibration / scale,
                **{f"r{i}{j}": r[i, j] for i, j in np.ndindex(3, 3)},
            )
        )
        if status == "eligible":
            rows.extend([*row, key] for row in assignments(item, solution, scale))
    return options, rows


def collect(results):
    opts, rows = zip(*results)
    return (
        pd.DataFrame([o for group in opts for o in group]),
        pd.DataFrame([r for group in rows for r in group], columns=COLS),
    )


def real_refit(
    pool,
    raw,
    *,
    initial=Path("results/initial"),
    base=BASE,
    archive_path="data/raw.zip",
):
    _, tasks = real_tasks(initial, archive_path)
    opts = pd.read_csv(base / "orientations.csv", float_precision="round_trip")
    by_file = {k: g.to_dict("records") for k, g in opts.groupby("file")}
    names = set(raw.file)
    return collect(
        pool.map(refit, [(t, by_file[t[0]]) for t in tasks if t[0] in names])
    )


def select(opts, rows):
    """Build a reference from other frames that is invariant under a/c exchange."""
    options = (
        opts[opts.status == "eligible"]
        .set_index("option", verify_integrity=True)
        .copy()
    )
    top = options.groupby("file").score.idxmax()
    a = canonical(rows[HKL].to_numpy())
    b = canonical(swap_axes(a))
    _, idx = np.unique(np.vstack([a, b]), axis=0, return_inverse=True)
    family = np.minimum(*np.split(idx.ravel(), 2))
    t = rows[["file", "option"]].assign(family=family, log_i=np.log(rows.counts))
    t = t.groupby(["file", "option", "family"], as_index=False).log_i.median()
    t["signal"] = (t.log_i - t.groupby("option").log_i.transform("median")).clip(-2, 2)
    anchors = t[t.option.isin(top)]
    sums = anchors.groupby("family").signal.agg(["sum", "size"])
    own = anchors.set_index(["file", "family"]).signal.rename("own")
    t = t.join(sums, on="family").join(own, on=["file", "family"])
    support = t["size"] - t.own.notna().astype(int)
    # Downweight each family's signal when few frames support it.
    expected = (t["sum"] - t.own.fillna(0)) / (support + 3)
    agreement = (t.signal * expected).where(support > 0, 0).groupby(t.option).sum()
    options["agreement"] = agreement
    options["combined"] = options.score + 0.5 * agreement
    options["geometric"] = options.index.isin(top)
    options["selected"] = options.index.isin(options.groupby("file").combined.idxmax())
    return options


def simulate_one(case):
    item, truth, _ = case
    plane, records = search(item)
    options, rows = refit((item, records))
    return item, truth, plane, options, rows


def simulations(pool, out):
    rng = np.random.default_rng(seed + 51)
    cases = list(patterns(100, seed + 50))
    results = list(pool.map(simulate_one, cases))
    opts, rows = collect((o, r) for _, _, _, o, r in results)
    # Keep peak IDs separate from synthetic intensities.
    intensities = {}
    for item, truth, _, _, _ in results:
        for i, k in enumerate(canonical(truth)):
            value = (
                intensities.setdefault(tuple(k), rng.normal())
                if k.any()
                else rng.normal()
            )
            intensities[item[0], len(truth) - i] = np.exp(
                7 + value + rng.normal(0, 0.5)
            )
    synth = rows.copy()
    synth["counts"] = [intensities[f, i] for f, i in zip(rows.file, rows.counts)]
    groups = {k: g[COLS[:-1]].values.tolist() for k, g in rows.groupby("option")}
    report = []
    for model in ["clean", "noisy", "null"]:
        names = [i[0] for i, *_ in results if i[0].startswith(model)]
        eligible = synth[synth.file.isin(names)]
        choices = {}
        if not eligible.empty:
            scores = select(opts[opts.file.isin(names)], eligible)
            for method in ["geometric", "selected"]:
                choices[method] = (
                    scores[scores[method]].reset_index().set_index("file").option
                )
        for item, truth, plane, _, _ in results:
            name = item[0]
            if name not in names:
                continue
            for method in ["plane", "geometric", "selected"]:
                if method == "plane":
                    assignment = plane if len(plane) >= 12 else []
                else:
                    assignment = groups.get(choices.get(method, {}).get(name), [])
                report.append(
                    dict(
                        file=name,
                        model=model,
                        method=method,
                        **measure(assignment, truth),
                    )
                )
    df = pd.DataFrame(report)
    df.to_csv(out / "simulation.csv", index=False)
    print(
        df.groupby(["model", "method"]).agg(
            success=("success", "sum"), accepted=("assigned", lambda x: (x > 0).sum())
        ),
        flush=True,
    )


def load_data(out):
    raw, _, pred = inputs()
    options, rows, measures = [
        pd.read_csv(out / name, float_precision="round_trip")
        for name in ("orientations.csv", "indices.csv", "measurements.csv")
    ]
    if set(rows.option) != set(measures.option) or set(raw.file) != set(options.file):
        raise ValueError("Inconsistent inventory")
    return raw, pred, options, rows, measures


def panels(data, names):
    raw, pred, options, rows, measures = data
    rows = rows[rows.file.isin(names)]
    scores = select(options[options.file.isin(names)], rows)
    yield "plane", raw[raw.file.isin(names)], pred[pred.file.isin(names)], None
    for model in ["geometric", "selected"]:
        ids = scores.index[scores[model]]
        yield (
            model,
            rows[rows.option.isin(ids)],
            measures[measures.option.isin(ids)],
            scores,
        )


def evaluate(raw, pred, check=False):
    rms, prior, data = axis_inputs(raw)
    axes, w = choose_axes(rms, prior, data)
    swap = pd.Series(axes < 0, index=rms.index)
    parts = variants(raw, pred, swap)
    table, _ = estimate(parts["prediction"])
    strong = pd.MultiIndex.from_frame(parts["reference"][HKL]).unique()
    if check:
        linked = w.any(axis=1)
        stable = np.zeros(len(rms), int)
        families = np.random.default_rng(seed).permutation(data.family.unique())
        for group in np.array_split(families, 5):
            train = weights(matrix(data[~data.family.isin(group)], rms.index))
            alt = optimize(train, prior)
            if (axes[linked] @ alt[linked]) < 0:
                alt = -alt
            stable += axes == alt
        rms["linked"] = linked
        rms["stable"] = stable
        rms["swap"] = swap
    return hybridize(table), strong, rms


def run_solvers(out, data, names):
    jobs = []
    stats = []
    with ThreadPoolExecutor(3) as pool:
        for method, raw, pred, scores in panels(data, names):
            path = out / method
            path.mkdir()
            table, strong, rms = evaluate(raw, pred, True)
            if scores is not None:
                rms = rms.join(
                    scores[scores[method]]
                    .reset_index()
                    .set_index("file")[["rank", "option"]]
                )
                if method == "selected":
                    scores.to_csv(out / "selection.csv")
            rms.to_csv(path / "choices.csv")
            table.to_csv(path / "intensities.csv")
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
                        method=method,
                        limit=label,
                        frames=len(rms),
                        linked=int(rms.linked.sum()),
                        stable=int((rms.linked & (rms.stable == 5)).sum()),
                        spots=len(raw),
                        indexed_unique=len(strong),
                        sampled=len(selected),
                    )
                )
                jobs.append(pool.submit(run_shelxt, target))
        for row, job in zip(stats, jobs):
            row["shelxt"] = job.result()
    pd.DataFrame(stats).to_csv(out / "shelxt.csv", index=False)


def batch(task):
    out, trials = task
    data = load_data(out)
    names = data[3].file.unique()
    records = []
    for trial in trials:
        tables = {}
        for i, files in enumerate(split(names, trial)):
            for method, raw, pred, _ in panels(data, files):
                t, strong, _ = evaluate(raw, pred)
                tables[method, i] = (t, strong)
        common = tables["plane", 0][0].index
        indexed = common
        for t, strong in tables.values():
            common = common.intersection(t.index)
            indexed = indexed.intersection(t.index).intersection(strong)
        for scope, keys in [("all", common), ("intersection", indexed)]:
            for method in ["plane", "geometric", "selected"]:
                a, b = (tables[method, i][0].loc[keys] for i in [0, 1])
                for shell, mask in [
                    ("total", a.q > 0),
                    ("1<d<1.2", (a.q > 1 / 1.2) & (a.q < 1)),
                    ("d<=1", a.q >= 1),
                ]:
                    cc = pearson(a.direct.values[mask], b.direct.values[mask])
                    records.append(
                        dict(
                            trial=trial,
                            method=method,
                            scope=scope,
                            shell=shell,
                            common=int(mask.sum()),
                            cc=cc,
                        )
                    )
    return records


def compare(out):
    data = load_data(out)
    names = data[3].file.unique()
    with ProcessPoolExecutor(10) as pool:
        jobs = [
            pool.submit(batch, (out, range(i, i + 10))) for i in range(100, 200, 10)
        ]
        run_solvers(out, data, names)
        records = pd.DataFrame([r for job in jobs for r in job.result()])
    records.to_csv(out / "splits.csv", index=False)
    summary = records.groupby(["scope", "shell", "method"]).agg(
        n=("cc", "count"),
        common=("common", "median"),
        cc_half=("cc", "median"),
        p05=("cc", lambda x: x.quantile(0.05)),
        p95=("cc", lambda x: x.quantile(0.95)),
    )
    summary.to_csv(out / "summary.csv")


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    raw, _, _ = inputs()
    with ProcessPoolExecutor(12) as pool:
        options, rows = real_refit(pool, raw)
        options.to_csv(out / "orientations.csv", index=False)
        rows.to_csv(out / "indices.csv", index=False)
        simulations(pool, out)
    extract(rows, options=options).to_csv(out / "measurements.csv", index=False)
    compare(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
