"""Check for parity-dependent signal deficits without assuming a space group."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from src.diffraction.axes.axis_probabilities import held_errors, solvers
from src.diffraction.validation.partiality_control import merge
from src.diffraction.axes.disambiguation import HKL
from src.diffraction.axes.em_indexing import (
    CASES,
    ROOT,
    Collective,
    family_keys,
    fit,
    folds,
    load_case,
    read_axes,
    sources,
)
from src.diffraction.validation.simulation import reciprocal, seed
from src.diffraction.structure.reflections import canonical, swap_axes


def rules():
    # Test general reflections, planes and axes. Skip rules invariant under axis exchange.
    for zeros in product([0, 1], repeat=3):
        for parity in product([0, 1], repeat=3):
            if not any(parity) or np.dot(zeros, parity):
                continue
            if (zeros, parity) == (zeros[::-1], parity[::-1]):
                continue
            name = "".join(k if not z else "0" for k, z in zip("hkl", zeros))
            name += "_" + "".join(k for k, m in zip("hkl", parity) if m)
            yield name, zeros, parity


RULES = {name: (z, p) for name, z, p in rules()}


def odd(hkl, rule):
    z, p = RULES[rule]
    return np.all(hkl * np.array(z) == 0, axis=1) & ((hkl @ np.array(p)) % 2 == 1)


def measurements(pred):
    # Count each canonical index once per frame, even for opposite spots.
    t = pred[["file", *HKL]].copy()
    t[HKL] = canonical(t[HKL].to_numpy())
    t["hit"] = (pred.counts > 3 * pred.sigma).astype(float)
    t = t.groupby(["file", *HKL], as_index=False).hit.mean()
    keys = t[HKL].to_numpy()
    a = np.linalg.norm(keys @ reciprocal, axis=1)
    b = np.linalg.norm(swap_axes(keys) @ reciprocal, axis=1)
    t["shell"] = np.floor(4 * (a + b)).astype(int)
    return t[np.maximum(a, b) < 1.15].copy()


def signs(t, rule):
    h = t[HKL].to_numpy()
    return odd(h, rule).astype(int) - odd(swap_axes(h), rule).astype(int)


def discover(t, axes):
    # Compare observations within the same frame and resolution shell.
    rows = []
    s = t.file.map(axes).to_numpy()
    if not np.isfinite(s).all():
        raise ValueError("Missing axis assignments")
    for rule in RULES:
        d = signs(t, rule) * s
        sub = t.assign(d=d).loc[d != 0]
        if sub.empty:
            continue
        grouped = (
            sub.groupby(["file", "shell", "d"])
            .hit.mean()
            .unstack()
            .reindex(columns=[-1, 1])
            .dropna()
        )
        gap = (grouped[-1] - grouped[1]).groupby(level="file").mean()
        if len(gap) < 10:
            continue
        rows.append(
            dict(
                rule=rule,
                frames=len(gap),
                gap=gap.mean(),
                score=gap.mean() / max(gap.std(), 0.05) * np.sqrt(len(gap)),
            )
        )
    if not rows:
        raise ValueError("No rules can be tested")
    return (
        pd.DataFrame(rows)
        .sort_values("score", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def learn(t, axes, rule):
    d = signs(t, rule) * t.file.map(axes).values
    counts = t.assign(d=d).loc[d != 0].groupby(["shell", "d"]).hit.agg(["sum", "size"])
    shell = t.groupby("shell").hit.mean()
    rates = (
        counts["sum"]
        + 10 * counts.index.get_level_values("shell").map(shell).to_numpy()
    ) / (counts["size"] + 10)
    r = rates.unstack().reindex(columns=[-1, 1]).dropna().clip(0.005, 0.995)
    return r[r[-1] > r[1]]


def evidence(t, files, rule, rates):
    d = signs(t, rule)
    low = t.shell.map(rates[1]).values
    high = t.shell.map(rates[-1]).values
    y = t.hit.to_numpy()
    use = (d != 0) & np.isfinite(low) & np.isfinite(high)
    ll = d[use] * (
        y[use] * (logit(low[use]) - logit(high[use]))
        + np.log1p(-low[use])
        - np.log1p(-high[use])
    )
    df = pd.DataFrame(dict(file=t.file.values[use], ll=ll))
    g = df.groupby("file").ll.agg(["sum", "size"]).reindex(files, fill_value=0)
    # Downweight correlated measurements and limit the influence of outliers.
    return (g["sum"] / np.sqrt(g["size"].clip(lower=1))).clip(-2, 2).to_numpy()


def field(data, files, prior, s):
    diff, n = Collective(data, files).scores(s)
    return diff * np.sqrt(n) + 0.25 * prior


def adjust(base, hint):
    return np.where(base + hint >= 0, 1, -1)


def train_frames(task):
    fold, files, prior, df, t, held, plane = task
    test = files.isin(held)
    train_files = files[~test]
    train = df[df.file.isin(train_files)]
    _, em, _ = fit(train, train_files, prior[~test])
    axis = pd.Series(em, index=train_files)
    a = t[t.file.isin(train_files)]
    ranking = discover(a, axis)
    if plane:
        ranking = ranking[ranking.rule.str.startswith("h0l_")]
    rule = ranking.iloc[0].rule
    rates = learn(a, axis, rule)
    # Exclude all potential voting indices from the test reference.
    test_d = t[t.file.isin(held)].copy()
    d = signs(test_d, rule)
    hk = test_d[HKL].to_numpy()
    family = np.minimum.reduce(
        [
            np.ravel_multi_index((k + 32).T, (65, 65, 65))
            for k in (hk, canonical(swap_axes(hk)))
        ]
    )
    rng = np.random.default_rng([seed + 410, fold])
    fam = rng.permutation(np.unique(family[d != 0]))
    held_out = np.isin(family, fam[::2]) & (d != 0)
    train_hints = test_d[~held_out]
    hints = evidence(train_hints, files[test], rule, rates)
    # The EM evaluation data exclude all held-out families.
    mask = df.family.isin(test_d.loc[held_out, "family_id"])
    valid = df[df.file.isin(held) & ~mask]
    model_data = train.copy()
    rows = []
    for i, name in enumerate(files[test]):
        one = valid[valid.file == name]
        joint = pd.concat([model_data, one], ignore_index=True)
        scores, n = Collective(joint, train_files.append(pd.Index([name]))).scores(
            np.r_[em, 1]
        )
        f = scores[-1] * np.sqrt(n[-1]) + 0.25 * prior[test][i]
        rows.append(dict(file=name, fold=fold, rule=rule, base=f, hint=hints[i]))
    choices = pd.DataFrame(rows).set_index("file")
    check = test_d.loc[held_out].copy()
    check["sign"] = d[held_out]
    check["low"] = check.shell.map(rates[1])
    check["high"] = check.shell.map(rates[-1])
    return choices, check.dropna(subset=["low", "high"])


def id_map(raw, pred, t):
    first = family_keys(raw)
    strong = family_keys(pred[pred.counts > 3 * pred.sigma])
    mapping = {tuple(key): i for i, key in enumerate(first)}
    for key in strong:
        mapping.setdefault(tuple(key), len(mapping))
    keys = t[HKL].to_numpy()
    t = t.copy()
    t["family_id"] = [
        mapping.setdefault(min(tuple(a), tuple(b)), len(mapping))
        for a, b in zip(keys, canonical(swap_axes(keys)))
    ]
    return t


def frame_check(out, files, prior, src, t, plane=False):
    groups = np.array_split(np.random.default_rng(seed + 409).permutation(files), 5)
    with ProcessPoolExecutor(5) as pool:
        result = list(
            pool.map(
                train_frames,
                [
                    (i, files, prior, src["integration"], t, g, plane)
                    for i, g in enumerate(groups)
                ],
            )
        )
    choices = pd.concat([c for c, _ in result])
    choices.to_csv(out / "image_validation.csv")
    held = pd.concat([c for _, c in result])
    for name, value in [("em", choices.base), ("corrected", choices.base + choices.hint)]:
        odd_index = (
            held.sign
            * held.file.map(pd.Series(np.where(value >= 0, 1, -1), index=value.index))
            > 0
        )
        held[name] = np.where(odd_index, held.low, held.high)
    held["neutral"] = (held.low + held.high) / 2
    held.to_csv(out / "signal_validation.csv", index=False)


def setup(out):
    out.mkdir(parents=True, exist_ok=False)
    raw, pred = load_case("real")
    files, prior, src = sources(raw, pred)
    t = id_map(raw, pred, measurements(pred))
    axes = read_axes(ROOT / "em_v2/real", files)["em_integration"]
    ranking = discover(t, pd.Series(axes, index=files))
    ranking.to_csv(out / "rules.csv", index=False)
    print(ranking, flush=True)
    frame_check(out, files, prior, src, t)
    (out / "plane").mkdir()
    frame_check(out / "plane", files, prior, src, t, True)


def decision(t, files, prior, df, em, plane):
    axis = pd.Series(em, index=files)
    ranking = discover(t, axis)
    if plane:
        ranking = ranking[ranking.rule.str.startswith("h0l_")]
    rule = ranking.iloc[0].rule
    rates = learn(t, axis, rule)
    base = field(df, files, prior, em)
    hint = evidence(t, files, rule, rates)
    return adjust(base, hint), rule, hint


def compare(out):
    raw, pred = load_case("real")
    files, prior, src = sources(raw, pred)
    t = id_map(raw, pred, measurements(pred))
    cv = []
    choices = pd.DataFrame(index=files)
    for i, held in enumerate([[], *folds(*src.values())], -1):
        train = t[~t.family_id.isin(held)]
        data = src["integration"]
        mask = data.family.isin(held)
        em = read_axes(ROOT / "em_v2/real", files, i)["em_integration"]
        labels = {"em": em}
        for name, plane in [("general", False), ("plane", True)]:
            s, rule, hint = decision(train, files, prior, data[~mask], em, plane)
            labels[name] = s
            if i < 0:
                choices[name + "_rule"] = rule
                choices[name + "_hint"] = hint
        if i < 0:
            full = labels
            for name, s in labels.items():
                choices[name] = s < 0
                choices[name + "_stable"] = 0
            continue
        for name, s in labels.items():
            sign = -1 if full[name] @ s < 0 else 1
            choices[name + "_stable"] += (full[name] == s * sign).astype(int)
        cv.append(held_errors(data[~mask], data[mask], files, labels).assign(fold=i))
    choices.to_csv(out / "choices.csv")
    df = pd.concat(cv, ignore_index=True)
    ref = pd.read_csv(ROOT / "em_v2/predictions_integration.csv")
    np.testing.assert_allclose(df.em, ref.em_integration, atol=1e-10)
    df.to_csv(out / "predictions.csv", index=False)
    linked = (
        pd.read_csv(ROOT / "validation/316/choices.csv", index_col="file")
        .loc[files]
        .linked
    )
    rows = []
    for name in full:
        rows.append(
            dict(
                method=name,
                changed=sum(choices[name] != choices.em),
                stable=sum(linked & (choices[name + "_stable"] == 5)),
                n=len(df),
                mae=(df[name] - df.contrast).abs().mean(),
                cc=df[name].corr(df.contrast),
            )
        )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    tables = {name: merge(raw, pred, choices[name]) for name in ["general", "plane"]}
    solvers(out, tables, "shelxt.csv")


def controls(out):
    stats = []
    for name in ("sim613", "sim299"):
        raw, pred = load_case(name)
        files, prior, src = sources(raw, pred)
        em = read_axes(ROOT / "em_v2" / name, files)["em_integration"]
        truth = pd.read_csv(CASES[name] / "frames.csv").set_index("file").loc[files]
        t = measurements(pred)
        ranking = discover(t, pd.Series(em, index=files))
        ranking.to_csv(out / (name + "_rules.csv"), index=False)
        for label in ["em", "general", "plane"]:
            if label == "em":
                s, rule = em, "none"
            elif label == "plane" and not ranking.rule.str.startswith("h0l_").any():
                stats.append(dict(case=name, method=label, rule="insufficient_support"))
                continue
            else:
                s, rule, _ = decision(
                    t, files, prior, src["integration"], em, label == "plane"
                )
            stats.append(
                dict(
                    case=name,
                    method=label,
                    rule=rule,
                    changed=sum(s != em),
                    correct=np.where(s < 0, truth.swap, truth.same).sum()
                    / truth.assigned.sum(),
                )
            )
    pd.DataFrame(stats).to_csv(out / "simulation.csv", index=False)
    rows = []
    for method, folder in [("general", out), ("plane", out / "plane")]:
        t = pd.read_csv(folder / "signal_validation.csv")
        for label in ["neutral", "em", "corrected"]:
            err = (t[label] - t.hit) ** 2
            rows.append(
                dict(
                    method=method,
                    test=label,
                    n=len(t),
                    frames=t.file.nunique(),
                    mse=err.mean(),
                    per_frame=err.groupby(t.file).mean().mean(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "check.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    setup(path)
    compare(path)
    controls(path)
