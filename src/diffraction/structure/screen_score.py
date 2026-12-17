"""Refine blind SHELXT models and evaluate on complete withheld HKL families."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import re
import subprocess

import gemmi
import networkx as nx
import numpy as np
import pandas as pd

from src.diffraction.structure.scattering import factor, sfac
from src.diffraction.structure.symmetry import HKL, chemistry, distances, swap_axes


def orientation(text, h):
    line = next(
        s for s in text.splitlines() if s.startswith("REM") and "Orientation " in s
    )
    kind = line.split("Orientation ")[1].strip()
    if kind == "as input":
        return h
    if kind == "a'=c, b'=-b, c'=a":
        return swap_axes(h)
    raise ValueError(kind)


def model(text):
    lines = text.split("HKLF")[0].splitlines()

    def card(name):
        return next(s for s in lines if s.startswith(name + " ")).split()[1:]

    cell = gemmi.UnitCell(*map(float, card("CELL")[1:]))
    lattice = int(card("LATT")[0])
    if abs(lattice) != 1:
        raise ValueError("Nonprimitive lattice")
    atoms = [s.split() for s in lines if re.match(r"^[A-Z]+[0-9]\w*\s+\d+\s", s)]
    sites = np.array([a[2:7] for a in atoms], float)
    if not len(sites) or not np.isfinite(sites).all():
        raise ValueError("Invalid atomic sites")
    xyz, occ, u = sites[:, :3], sites[:, 3] - 10, sites[:, 4]
    if not np.all(np.isin(occ, [0.5, 1.0])):
        raise ValueError("Unexpected occupancy")
    op = gemmi.Op("".join(card("SYMM")).lower())
    mates = np.array([op.apply_to_xyz(x) for x in xyz])
    points = np.stack([xyz, mates])
    if lattice > 0:
        points = np.concatenate([points, -points])
    labels = np.array([a[0][0] for a in atoms])
    return cell, points, labels, occ, u


def order_acetyl(indices, distances):
    # Both terminal atoms are leaves in the unlabelled aspirin graph. Assign the
    # shorter acetyl bond to carbonyl O (11), the longer to methyl C (12).
    ix = indices.copy()
    if distances[ix[10], ix[11]] > distances[ix[10], ix[12]]:
        ix[11], ix[12] = ix[12], ix[11]
    return ix


def connectivity(cell, points):
    graph, elements = chemistry()
    n = points.shape[1]
    flat = points.reshape(-1, 3)
    d = distances(flat, flat, cell)
    np.fill_diagonal(d, np.inf)
    for cutoff in (1.75, 1.65, 1.85, 1.55, 1.95):
        g = nx.from_numpy_array(d < cutoff)
        for group in nx.connected_components(g):
            if len(group) != 13:
                continue
            match = next(
                nx.isomorphism.GraphMatcher(
                    graph, g.subgraph(group)
                ).isomorphisms_iter(),
                None,
            )
            if match is None:
                continue
            ix = np.array([match[i] for i in range(13)])
            if len(set(ix % n)) == 13:
                ix = order_acetyl(ix, d)
                lengths = [d[ix[i], ix[j]] for i, j in graph.edges]
                return ix % n, elements, min(lengths), max(lengths)
    return None


def amplitudes(h, cell, points, labels, occ, u):
    q2 = cell.calculate_1_d2_array(h.astype(np.int32))
    factors = np.stack([factor(e, q2 / 4) for e in "CO"], axis=1)
    weights = (
        factors[:, (labels == "O").astype(int)]
        * occ
        * np.exp(-2 * np.pi**2 * q2[:, None] * u)
    )
    waves = sum(np.exp(2j * np.pi * h @ x.T) for x in points)
    return np.abs(np.sum(weights * waves, axis=1))


def evaluate(obs, calc, held):
    # Fit one amplitude scale using training data only, including systematic absences.
    y = np.sqrt(np.maximum(obs, 0))
    train = ~held
    denom = calc[train] @ calc[train]
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Invalid amplitude scale")
    pred = calc * ((y[train] @ calc[train]) / denom)

    def residual(mask):
        return abs(y[mask] - pred[mask]).sum() / y[mask].sum()

    return dict(
        work=residual(train), test=residual(held) if held.any() else np.nan
    ), pred


@lru_cache
def cards():
    return "\n".join(sfac(e, 0.6)[0] for e in "CO")


def refine(folder, text, hkl):
    folder.mkdir()
    ins = text.replace("SFAC C O H", cards()).replace("UNIT 36 16 32", "UNIT 36 16")
    (folder / "fit.ins").write_text(ins)
    (folder / "fit.hkl").write_bytes(hkl.read_bytes())
    with (folder / "fit.log").open("x") as stream:
        subprocess.run(
            ["shelxl", "fit", "-t1"],
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    log = (folder / "fit.log").read_text()
    m = re.search(r"and\s+([0-9.]+) for all\s+(\d+) data", log)
    if not m or "finished at" not in log:
        raise RuntimeError("Incomplete SHELXL refinement")
    return (folder / "fit.res").read_text(), float(m[1]), int(m[2])


def relabel(text, match):
    indices, elements, *_ = match
    mapping = dict(zip(indices, elements))
    rows = text.splitlines()
    i = 0
    for j, line in enumerate(rows):
        if re.match(r"^[CO][0-9]\w*\s+\d+\s", line):
            el = mapping[i]
            rows[j] = f"{el}{i+1} {1 if el == 'C' else 2} " + " ".join(line.split()[2:])
            i += 1
    return "\n".join(rows) + "\n"


def check_training(path, expected):
    lines = path.read_text().splitlines()
    if any(
        re.match(r"^\s*[-+]?\d+\s+[-+]?\d+\s+[-+]?\d+\s+", line)
        for line in lines[len(expected) + 1 :]
    ):
        raise ValueError(f"Unexpected multiple HKL blocks in {path}")
    indices = np.array(
        [
            [int(line[k : k + 4]) for k in (0, 4, 8)]
            for line in lines[: len(expected) + 1]
        ]
    )
    if (
        len(indices) != len(expected) + 1
        or indices[-1].any()
        or not np.array_equal(indices[:-1], expected)
    ):
        raise ValueError(f"Unexpected training reflections in {path}")


def score(source, dest):
    pipeline, fold, option = source.parts[-4:-1]
    text = source.read_text()
    df = pd.read_csv(source.parents[1] / "data.csv")
    h = orientation(text, df[HKL].to_numpy())
    held = df.held.to_numpy()
    base = dict(
        pipeline=pipeline,
        fold=fold,
        option=option,
        solution=source.stem,
        group=text.splitlines()[0].split()[-1],
        held=held.sum(),
    )
    try:
        check_training(source.with_suffix(".hkl"), h[~held])
    except ValueError as exc:
        return [dict(**base, status="invalid_training_file", error=str(exc))]
    if "SFAC C O H\n" not in text:
        return [dict(**base, status="unexpected_element")]
    cell, pts, labels, occ, _ = model(text)
    modes = {"raw": text}
    if pts.shape[:2] == (4, 13) and (occ == 1).all():
        match = connectivity(cell, pts)
        if match is not None:
            modes["graph"] = relabel(text, match)
    results = []
    for mode, ins in modes.items():
        folder = dest / mode
        row = dict(**base, mode=mode)
        try:
            res, r1, n = refine(folder, ins, source.with_suffix(".hkl"))
            cell, pts, labels, occ, u = model(res)
            match = connectivity(cell, pts)
            row.update(
                r1=r1,
                n=n,
                min_u=min(u),
                sites=len(labels),
                oxygen=int(sum(labels == "O")),
                connected=match is not None,
                multiplicity=len(pts),
            )
            if match is not None:
                ix, elements, low, high = match
                row.update(
                    assigned=sum(elements == labels[ix]), shortest=low, longest=high
                )
            if min(u) <= 0 or max(u) > 1:
                row.update(status="invalid_displacement")
            else:
                calc = amplitudes(h, cell, pts, labels, occ, u)
                scores, pred = evaluate(df.I.to_numpy(), calc, held)
                row.update(**scores, status="ok")
                df.assign(pred=pred).to_csv(folder / "predictions.csv", index=False)
        except (RuntimeError, ValueError, subprocess.CalledProcessError) as err:
            row.update(status="failed", error=str(err))
        results.append(row)
    return results


def shortlist(table):
    # Choose the chemical model on working data only. Keep failures visible in scores.csv.
    eligible = table[
        (table.status == "ok") & (table["mode"] == "graph") & (table.assigned == 13)
    ]
    for key in ("n", "sites", "oxygen", "multiplicity", "assigned"):
        if key in eligible:
            eligible = eligible.astype({key: "Int64"})
    return eligible.sort_values(["work", "option", "solution"]).drop_duplicates(
        ["pipeline", "fold"]
    )


def export_candidate(path, dest):
    text = path.read_text()
    cell, pts, labels, occ, u = model(text)
    op = next(line[5:] for line in text.splitlines() if line.startswith("SYMM "))
    group = gemmi.GroupOps(
        [gemmi.Op("x,y,z"), gemmi.Op("-x,-y,-z"), gemmi.Op(op.lower().replace(" ", ""))]
    )
    group.add_missing_elements()
    sg = gemmi.find_spacegroup_by_ops(group)
    if sg is None or len(pts) != 4 or not np.all(occ == 1):
        raise ValueError(path)
    structure = gemmi.SmallStructure()
    structure.name = "experimental_candidate_no_hydrogens"
    structure.cell = cell
    structure.spacegroup_hm = sg.hm
    for i, (x, el, displacement) in enumerate(zip(pts[0], labels, u), 1):
        site = gemmi.SmallStructure.Site()
        site.label = f"{el}{i}"
        site.type_symbol = str(el)
        site.fract = gemmi.Fractional(*x)
        site.u_iso = float(displacement)
        site.occ = 1
        structure.add_site(site)
    structure.make_cif_block().write_file(str(dest))
    check = gemmi.read_small_structure(str(dest))
    if len(check.get_all_unit_cell_sites()) != 52 or [
        a.element.name for a in check.sites
    ] != list(labels):
        raise ValueError("Invalid candidate CIF")


def candidates(table, out):
    if "assigned" not in table:
        return []
    chosen = shortlist(table)
    chosen.to_csv(out / "shortlist.csv", index=False)
    for row in chosen.itertuples():
        if row.fold == "full":
            path = out / row.pipeline / row.fold / row.option / row.solution / row.mode
            export_candidate(path / "fit.res", out / (row.pipeline + "_candidate.cif"))

    return chosen.to_dict(orient="records")


def main(search, out, workers):
    out.mkdir(parents=True)
    trials = []
    jobs = []
    for folder in sorted(search.glob("*/*/*/trial.ins")):
        folder = folder.parent
        log = (folder / "trial.log").read_text()
        if "SHELXT finished" not in log:
            raise RuntimeError(folder)
        files = sorted(folder.glob("trial_*.res"))
        counts = re.search(
            r"(\d+) Centrosymmetric and\s+(\d+) non-centrosymmetric", log
        )
        trials.append(
            dict(
                pipeline=folder.parts[-3],
                fold=folder.parts[-2],
                option=folder.name,
                solutions=len(files),
                centric=int(counts[1]) if counts else None,
                acentric=int(counts[2]) if counts else None,
            )
        )
        for source in files:
            dest = out / source.relative_to(search).with_suffix("")
            dest.mkdir(parents=True)
            jobs.append((source, dest))
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)
    cards()
    with ThreadPoolExecutor(workers) as pool:
        rows = [
            r for result in pool.map(lambda args: score(*args), jobs) for r in result
        ]
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    if table.empty or not (table.status == "ok").any():
        raise ValueError("No valid refinements. Inspect trials.csv and scores.csv")
    valid = table[(table.status == "ok") & (table.fold != "full")]
    keys = ["pipeline", "option", "group", "mode"]
    selected = valid.sort_values(["work", "solution"]).drop_duplicates(keys + ["fold"])
    selected.groupby(keys).agg(
        folds=("fold", "size"),
        reflections=("held", "sum"),
        median_work=("work", "median"),
        median_test=("test", "median"),
        connected=("connected", "sum"),
    ).to_csv(out / "validation.csv")
    chosen = candidates(table, out)
    print(table.status.value_counts())
    return chosen


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("search", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    main(args.search, args.output, args.workers)
