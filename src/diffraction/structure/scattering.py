"""Refine aspirin with a kinematic model and C4322 electron scattering factors."""

import argparse
import re
import subprocess
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.diffraction.structure.symmetry import HKL, distances, refined, swap_axes, chemistry

ROOT = Path("results/symmetry_v2")


def factor(symbol, s2):
    coef = gemmi.Element(symbol).c4322
    return np.array([coef.calculate_sf(float(v)) for v in s2])


def sfac(symbol, smax):
    # SHELXL accepts four Gaussians and a constant. C4322 uses five Gaussians.
    s2 = np.linspace(0, smax, 500) ** 2
    target = factor(symbol, s2)
    a, b = np.split(np.asarray(gemmi.Element(symbol).c4322.get_coefs()), 2)

    def evaluate(p, x):
        return np.exp(-x[:, None] * p[1:8:2]) @ p[:8:2] + p[8]

    start = np.r_[np.column_stack((a[1:], b[1:])).ravel(), a[0]]
    fit = least_squares(lambda p: evaluate(p, s2) / target - 1, start, max_nfev=3000)
    if not fit.success:
        raise RuntimeError(fit.message)
    p = fit.x.round(7)
    grid = np.linspace(0, smax, 2001) ** 2
    error = np.max(abs(evaluate(p, grid) / factor(symbol, grid) - 1))
    if error > 0.0001:
        raise ValueError(error)
    radius_mass = {"C": "0.77 12.011", "O": "0.73 15.999"}[symbol]
    nums = [f"{v:.7f}" for v in p]
    return (
        f"SFAC {symbol} "
        + " ".join(nums[:4])
        + " =\n  "
        + " ".join(nums[4:])
        + " 0 0 0 "
        + radius_mass
    ), error


def run(src, dest, cards, restraint):
    dest.mkdir()
    ins = (src / "model.ins").read_text()
    if ins.count("SFAC C O") != 1 or "SYMM X, 1/2-Y, 1/2+Z" not in ins:
        raise ValueError(src)
    if restraint:
        ins = ins.replace("BOND\n", "BOND\nSADI 0.025 C7 O8 C11 O12\n")
    (dest / "model.ins").write_text(ins.replace("SFAC C O", cards))
    (dest / "model.hkl").write_bytes((src / "model.hkl").read_bytes())
    with (dest / "model.log").open("x") as stream:
        subprocess.run(
            ["shelxl", "model", "-t2"],
            cwd=dest,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return dest


def predict(h, cell, xyz, labels, u):
    q2 = cell.calculate_1_d2_array(h.astype(np.int32))
    f = np.array([factor(e, q2 / 4) for e in "CO"]).T[:, (labels == "O").astype(int)]
    glide = xyz * [1, -1, 1] + [0, 0.5, 0.5]
    waves = np.cos(2 * np.pi * h @ xyz.T) + np.cos(2 * np.pi * h @ glide.T)
    intensity = (
        2 * (waves * f * np.exp(-2 * np.pi**2 * q2[:, None] * u)).sum(axis=1)
    ) ** 2

    intensity[absent(h)] = 0.0
    return intensity


def absent(h):
    # Apply the extinction conditions of the experimental model checked in run().
    a, b, c = h.T
    return ((b == 0) & (c % 2 != 0)) | ((a == 0) & (c == 0) & (b % 2 != 0))


def main(out):
    out.mkdir(parents=True)
    df = pd.read_csv(ROOT / "chemistry_predictions.csv")
    if df.duplicated(HKL).any() or set(df.fold) != {f"fold{i}" for i in range(10)}:
        raise ValueError("Invalid split")
    smax = max(0.6, df.q.max() / 2)
    cards = []
    for symbol in "CO":
        card, err = sfac(symbol, smax)
        print(symbol, err)
        cards.append(card)
    cif = gemmi.cif.read_file(str(ROOT / "aspirin_candidate_no_H.cif"))
    block = cif.sole_block()
    cell = gemmi.make_small_structure_from_block(block).cell
    choices = pd.read_csv(ROOT / "positions.csv").model
    sources = {"total": ROOT / "monoclinic_a_0_ring"}
    for model in choices:
        if model.startswith("fold") and "_" in model:
            name, choice = model.split("_")
            sources[name] = ROOT / name / choice
    if set(sources) != {"total", *df.fold}:
        raise ValueError("Missing starting models")
    rows = []
    bonds = []
    for name, src in sources.items():
        dest = out / name
        dest.mkdir()
        counts = set()
        for mode in ("initial", "electrons", "electrons_sadi"):
            folder = (
                src
                if mode == "initial"
                else run(src, dest / mode, "\n".join(cards), mode.endswith("sadi"))
            )
            log = (folder / "model.log").read_text()
            match = re.search(r"and\s+([0-9.]+) for all\s+(\d+) data", log)
            if not match or "finished at" not in log:
                raise RuntimeError(folder)
            counts.add(int(match[2]))
            xyz, labels, u = refined(folder)
            graph, expected = chemistry()
            if not np.array_equal(labels, expected):
                raise ValueError(folder)
            d = distances(xyz, xyz, cell)
            rows.append(
                dict(
                    fold=name,
                    mode=mode,
                    n=int(match[2]),
                    R1=float(match[1]),
                    Umin=u.min(),
                    Umax=u.max(),
                    CO=d[10, 11],
                    CC=d[10, 12],
                )
            )
            if name == "total":
                for i, j in graph.edges:
                    bonds.append(
                        dict(
                            mode=mode,
                            a=labels[i] + str(i + 1),
                            b=labels[j] + str(j + 1),
                            distance=d[i, j],
                        )
                    )
                if mode != "initial":
                    sites = block.find(
                        "_atom_site_",
                        ["label", "fract_x", "fract_y", "fract_z", "U_iso_or_equiv"],
                    )
                    for i, row in enumerate(sites):
                        if row[0] != labels[i] + str(i + 1):
                            raise ValueError(row[0])
                        for j, num in enumerate([*xyz[i], u[i]], 1):
                            row[j] = str(num)
                    cif.write_file(str(out / (mode + ".cif")))
                continue
            mask = df.fold == name
            h = swap_axes(df.loc[mask, HKL].to_numpy())
            if not np.allclose(
                df.loc[mask, "q"] ** 2, cell.calculate_1_d2_array(h.astype(np.int32))
            ):
                raise ValueError(name)
            raw = predict(h, cell, xyz, labels, 0.0)
            if mode == "initial" and not np.allclose(raw, df.loc[mask, "geometry"]):
                raise ValueError("Could not reproduce the initial predictions")
            df.loc[mask, mode + "_without_U"] = raw
            df.loc[mask, mode + "_with_U"] = predict(h, cell, xyz, labels, u)
        if len(counts) != 1:
            raise ValueError(counts)
    pd.DataFrame(rows).to_csv(out / "fits.csv", index=False)
    pd.DataFrame(bonds).to_csv(out / "bonds.csv", index=False)
    df["absent"] = absent(swap_axes(df[HKL].to_numpy()))
    df.to_csv(out / "predictions.csv", index=False)
    scores = []
    cols = [key for key in df if key.endswith("_U")]
    if not np.isfinite(df[cols]).all().all():
        raise ValueError("Invalid predictions")
    for zone, part in [
        ("all", df),
        ("allowed", df[~df.absent]),
        ("d<1.2", df[df.q > 1 / 1.2]),
        ("d>=1.2", df[df.q <= 1 / 1.2]),
    ]:
        ranks = part.groupby(np.floor(10 * part.q))[["mean", *cols]].rank(pct=True)
        scores.append(
            dict(zone=zone, n=len(part), **ranks.corr()["mean"].drop("mean").to_dict())
        )
    pd.DataFrame(scores).to_csv(out / "validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
