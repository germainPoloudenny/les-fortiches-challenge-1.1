"""Check a/c assignments on reflection families excluded before merging."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from src.diffraction.axes.absences import decision, measurements
from src.diffraction.axes.em_indexing import fit, sources, load_case
from src.diffraction.validation.partiality_control import merge
from src.diffraction.intensities.integration import write_hkl
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import seed
from src.diffraction.structure.reflections import canonical, swap_axes
from src.diffraction.structure.symmetry import (
    HKL,
    SOURCE,
    read,
    origins,
    complete,
    refine,
    refined,
    distances,
    op_string,
)
from src.diffraction.structure.scattering import predict, run, sfac
from src.diffraction.axes.axis_probabilities import held_errors
from src.diffraction.validation.simulation import reciprocal


def family(df):
    a = canonical(df[HKL].to_numpy())
    b = canonical(swap_axes(a))
    return np.minimum(*[np.ravel_multi_index((v + 32).T, (65,) * 3) for v in (a, b)])


def build(task):
    path, raw, pred, reserved = task
    path.mkdir()
    pd.Series(reserved, name="family").to_csv(path / "held_out.csv", index=False)
    t = raw[~np.isin(family(raw), reserved)]
    p = pred[~np.isin(family(pred), reserved)]
    files, prior, src = sources(t, p)
    if len(files) != raw.file.nunique():
        raise ValueError("Frame has no peaks")
    data = src["integration"]
    _, em, _ = fit(data, files, prior)
    base, rule, _ = decision(measurements(p), files, prior, data, em, True)
    swap = pd.Series(base < 0, index=files, name="swap")
    swap.to_csv(path / "axes.csv")
    eligible = t.groupby("file").size().loc[lambda n: n >= 12].index
    table = merge(t[t.file.isin(eligible)], p[p.file.isin(eligible)], swap)
    if np.isin(family(table.reset_index()), reserved).any():
        raise ValueError("Merge includes a held-out family")
    write_hkl(table, path, instructions=(SOURCE / "monoclinic.ins").read_text())
    print(path, rule, len(eligible), len(table), run_shelxt(path), flush=True)


def prepare(out):
    out.mkdir(parents=True)
    raw, pred = load_case("real")
    keys = np.union1d(family(raw), family(pred))
    groups = np.array_split(np.random.default_rng(seed + 731).permutation(keys), 10)
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                build, [(out / f"fold{i}", raw, pred, g) for i, g in enumerate(groups)]
            )
        )


def rebuild(path, dest):
    res = path / "monoclinic_a.res"
    if not res.exists():
        if "No satisfactory space group" in (path / "monoclinic.log").read_text():
            return None, "no_group"
        raise FileNotFoundError(res)
    if "a'=c, b'=-b, c'=a" not in res.read_text() or "in Pc" not in res.read_text():
        return None, "incompatible_frame"
    c, r, t, x, _ = read(res)
    o = max(origins(x, r, t, c), key=lambda a: a["score"])
    t = o["translation"]
    if op_string(r, t) != "X, 1/2-Y, 1/2+Z":
        return None, "incompatible_symmetry"
    m = complete(c, r, t, x - o["u"] / 2)
    if m is None:
        return None, "no_fragment"
    _, xyz, el = m
    options = []
    for num in range(2):
        folder = dest / f"choices{num}"
        refine(folder, res, c, r, t, xyz, el, True)
        d = distances(*([refined(folder)[0]] * 2), c)
        options.append((d[10, 11] - d[10, 12], folder))
        xyz[[11, 12]] = xyz[[12, 11]]
    cards = "\n".join(sfac(e, 0.6)[0] for e in "CO")
    folder = run(min(options)[1], dest / "electrons", cards, False)
    atoms = refined(folder)
    if min(atoms[-1]) <= 0:
        return None, "invalid_displacement"
    return (c, *atoms), "ok"


def vote(pred, model):
    # Assignment A in the original basis maps to (l,-k,h) in the SHELXT basis.
    a = canonical(pred[HKL].to_numpy())
    b = swap_axes(a)
    q = np.maximum(
        np.linalg.norm(a @ reciprocal, axis=1), np.linalg.norm(b @ reciprocal, axis=1)
    )
    use = (q < 1.15) & (canonical(b) != a).any(axis=1)
    data = pred.loc[use, ["file"]].copy()
    data["family"] = family(pred)[use]
    data["shell"] = np.floor(q[use] * 5)
    data["value"] = np.arcsinh((pred.counts / pred.sigma)[use].clip(-2, 50))
    data["delta"] = np.log1p(predict(b[use], *model)) - np.log1p(
        predict(a[use], *model)
    )
    data[HKL] = a[use]
    data = data.groupby(["file", "shell", "family", *HKL], as_index=False)[
        ["value", "delta"]
    ].mean()
    z = data[["value", "delta"]] - data.groupby(["file", "shell"])[
        ["value", "delta"]
    ].transform("mean")
    x = z.value * z.delta
    # Count each family once across both axis assignments and opposite peaks.
    parts = x.groupby([data.file, data.family]).sum()
    denom = np.sqrt((parts**2).groupby(level=0).sum())
    return parts.groupby(level=0).sum() / denom.replace(0, np.nan)


def choose(base, score):
    change = base * score < -2
    return np.where(change, -base, base)


def evaluate(root, out):
    out.mkdir(parents=True)
    raw, pred = load_case("real")
    files, _, src = sources(raw, pred)
    data = src["integration"]
    # Recover the family keys using the encoding from sources().
    from src.diffraction.axes.em_indexing import family_keys

    keys = family_keys(raw)
    mapping = {tuple(row): i for i, row in enumerate(keys)}
    for row in family_keys(pred[pred.counts > 3 * pred.sigma]):
        mapping.setdefault(tuple(row), len(mapping))
    ids = family(pd.DataFrame(list(mapping), columns=HKL))[data.family]
    scores = []
    errors = []
    all_keys = []
    for i in range(10):
        path = root / f"fold{i}"
        dest = out / path.name
        dest.mkdir()
        held = pd.read_csv(path / "held_out.csv").family.to_numpy()
        all_keys.extend(held)
        base = np.where(
            pd.read_csv(path / "axes.csv", index_col="file").loc[files, "swap"], -1, 1
        )
        model, status = rebuild(path, dest)
        score = (
            vote(pred[~np.isin(family(pred), held)], model).reindex(files).values
            if model
            else np.full(len(files), np.nan)
        )
        alt = choose(base, score)
        scores.append(
            pd.DataFrame(
                dict(file=files, fold=i, status=status, base=base, score=score, alt=alt)
            )
        )
        test = np.isin(ids, held)
        err = held_errors(data[~test], data[test], files, dict(base=base, alt=alt))
        err["changed"] = (base != alt)[files.get_indexer(err.file)]
        errors.append(err.assign(fold=i))
        print(i, status, (base != alt).sum(), len(err), flush=True)
    np.testing.assert_array_equal(
        np.sort(all_keys), np.union1d(family(raw), family(pred))
    )
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(out / "votes.csv", index=False)
    err = pd.concat(errors, ignore_index=True)
    err.to_csv(out / "predictions.csv", index=False)
    rows = []
    for label, part in [
        ("all", err),
        ("changed", err[err.changed]),
        *err.groupby("fold"),
    ]:
        for m in ["base", "alt"]:
            rows.append(
                dict(
                    group=label,
                    model=m,
                    n=len(part),
                    cc=part.contrast.corr(part[m]),
                    mae=(part.contrast - part[m]).abs().mean(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
    c = read(SOURCE / "monoclinic_a.res")[0]
    model = (c, *refined(Path("results/scattering_v3/total/electrons")))
    base = (
        pd.read_csv(SOURCE.parents[1] / "choices.csv", index_col="file")
        .loc[files, ["plane"]]
        .copy()
    )
    base["score"] = vote(pred, model)
    base["proposal"] = choose(np.where(base.plane, -1, 1), base.score.values) < 0
    base["change"] = base.plane != base.proposal
    valid = scores[scores.score.notna()].copy()
    valid["vote_B"] = valid.score < -2
    valid["vote_A"] = valid.score > 2
    base["folds"] = valid.groupby("file").size()
    for col in ["vote_A", "vote_B"]:
        base[col] = valid.groupby("file")[col].sum()
    base["agreement"] = np.where(base.proposal, base.vote_B, base.vote_A)
    base.sort_values(["change", "agreement"], ascending=False).to_csv(out / "images.csv")
    print(base.change.sum(), base[base.change].agreement.value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.source is None:
        prepare(args.output)
    else:
        evaluate(args.source, args.output)
