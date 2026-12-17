"""Search experimental SHELXT solutions for an inversion center."""

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import gemmi
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.diffraction.intensities.integration import write_hkl
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import seed
from src.diffraction.structure.reflections import canonical, swap_axes

SOURCE = Path("results/absences_v2/plane/all")
HKL = ["h", "k", "l"]


def split(table):
    h = table.index.to_frame(index=False).values
    keys = [
        min(tuple(a), tuple(b)) for a, b in zip(canonical(h), canonical(swap_axes(h)))
    ]
    ids = pd.factorize(pd.MultiIndex.from_tuples(keys))[0]
    for group in np.array_split(
        np.random.default_rng(seed + 454).permutation(np.unique(ids)), 10
    ):
        yield np.isin(ids, group)


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    table = pd.read_csv(SOURCE / "merging.csv").set_index(HKL)
    jobs = []
    with ThreadPoolExecutor(4) as pool:
        for i, held in enumerate(split(table)):
            path = out / f"fold{i}"
            path.mkdir()
            write_hkl(
                table[~held],
                path,
                instructions=(SOURCE / "monoclinic.ins").read_text(),
            )
            table[held].to_csv(path / "held_out.csv")
            jobs.append(pool.submit(run_shelxt, path))
        for i, job in enumerate(jobs):
            print(i, job.result(), flush=True)


def read(path):
    lines = path.read_text().split("HKLF")[0].splitlines()
    cell = gemmi.UnitCell(
        *map(float, next(line for line in lines if line.startswith("CELL")).split()[2:])
    )
    ops = [
        gemmi.Op(line[5:].lower().replace(" ", ""))
        for line in lines
        if line.startswith("SYMM ")
    ]
    if len(ops) != 1 or "LATT -1" not in lines:
        raise ValueError(path)
    op = ops[0]
    r = np.diag(np.array(op.rot) / op.DEN)
    t = np.array(op.tran) / op.DEN
    atoms = [line.split() for line in lines if re.match(r"^[CO][0-9]\w+\s+\d+\s", line)]
    xyz = np.array([a[2:5] for a in atoms], float)
    labels = np.array([a[0][0] for a in atoms])
    return cell, r, t, xyz, labels


def expand(x, r, t):
    return np.vstack([x, x * r + t]) % 1


def distances(x, y, cell):
    d = x[:, None] - y[None]
    return np.linalg.norm((d - np.rint(d)) @ np.array(cell.orth.mat).T, axis=2)


def origins(x, r, t, cell):
    # Invert x to u-x. Composition requires integer 2u along the reversed axes.
    y = expand(x, r, t)
    pairs = (x[:, None] + y[None]).reshape(-1, 3) % 1
    free = r == 1
    for fixed in product([0.0, 0.5], repeat=sum(~free)):
        points = pairs.copy()
        points[:, ~free] = fixed
        points = np.unique(points.round(3), axis=0)

        def score(u):
            d = distances(u[None, :] - x, y, cell)
            np.fill_diagonal(d, np.inf)
            np.fill_diagonal(d[:, len(x) :], np.inf)
            return np.exp(-0.5 * (d.min(axis=1) / 0.38) ** 2).sum()

        scores = np.array([score(u) for u in points])
        u = points[scores.argmax()].copy()
        for _ in range(8):
            d = distances(u[None, :] - x, y, cell)
            np.fill_diagonal(d, np.inf)
            np.fill_diagonal(d[:, len(x) :], np.inf)
            match = d.argmin(axis=1)
            offset = x + y[match] - u
            w = np.exp(-0.5 * (d.min(axis=1) / 0.38) ** 2)
            u[free] += np.average(offset - np.rint(offset), axis=0, weights=w)[free]
        d = distances(u - y, y, cell)
        i, j = linear_sum_assignment(d)
        yield dict(
            u=u % 1,
            score=score(u),
            near=int((d[i, j] < 0.45).sum()),
            median=np.median(d[i, j]),
            translation=(t + (r - 1) * u / 2) % 1,
        )


def molecule(x, r, t, cell, labels):
    graph, elements = chemistry()
    y = expand(x, r, t)
    d = distances(y, y, cell)
    np.fill_diagonal(d, np.inf)
    best = None
    for limit in [1.75, 1.65, 1.85, 1.95, 1.55]:
        g = nx.from_numpy_array(d < limit)
        for group in nx.connected_components(g):
            if len(group) != 13:
                continue
            for match in nx.isomorphism.GraphMatcher(
                graph, g.subgraph(group)
            ).isomorphisms_iter():
                idx = np.array([match[i] for i in range(13)])
                if len(set(idx % len(x))) != 13:
                    continue
                correct = int((labels[idx % len(x)] == elements).sum())
                if best is None or correct > best[0]:
                    coords = y[idx].copy()
                    for i, j in nx.bfs_edges(graph, 0):
                        coords[j] -= np.rint(coords[j] - coords[i])
                    best = correct, coords, elements
    return best


def op_string(r, t):
    return ", ".join(
        ("1/2" if abs(v - 0.5) < 1e-6 else "")
        + ("-" if s < 0 else "+" if abs(v - 0.5) < 1e-6 else "")
        + x
        for x, s, v in zip("XYZ", r, t)
    )


def refine(folder, source, cell, r, translation, xyz, elements, restrain=False):
    folder.mkdir()
    lines = source.read_text().splitlines()
    params = next(line for line in lines if line.startswith("CELL "))
    text = f"""TITL Experimental inversion search
{params}
{next(line for line in lines if line.startswith("ZERR "))}
LATT 1
SYMM {op_string(r,translation)}
SFAC C O
UNIT 36 16
L.S. 12
BOND
LIST 6
FMAP 2
PLAN 10
"""
    if restrain:
        text += """SADI 0.025 C1 C2 C2 C3 C3 C4 C4 C5 C5 C6 C6 C1
SADI 0.035 C1 C3 C2 C4 C3 C5 C4 C6 C5 C1 C6 C2
FLAT 0.04 C1 C2 C3 C4 C5 C6 C7 O10
FLAT 0.04 C1 C7 O8 O9
FLAT 0.04 O10 C11 O12 C13
"""
    for i, (el, q) in enumerate(zip(elements, xyz), 1):
        text += (
            f"{el}{i} {1 if el=='C' else 2} "
            + " ".join(f"{z:.7f}" for z in q)
            + " 11.0 0.05\n"
        )
    text += "HKLF 4\nEND\n"
    (folder / "model.ins").write_text(text)
    (folder / "model.hkl").write_bytes(source.with_suffix(".hkl").read_bytes())
    with (folder / "model.log").open("x") as stream:
        subprocess.run(
            ["shelxl", "model", "-t4"],
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    log = (folder / "model.log").read_text()
    if "finished at" not in log or not (folder / "model.res").stat().st_size:
        raise RuntimeError(folder)
    return float(re.search(r"and\s+([0-9.]+) for all", log).group(1))


def full(out):
    rows = []
    for p in sorted(SOURCE.glob("monoclinic_*/test.res")):
        c, r, t, x, labels = read(p)
        fragment = molecule(x, r, t, c, labels)
        correct, xyz, el = fragment
        options = sorted(origins(x, r, t, c), key=lambda d: -d["score"])
        for j, o in enumerate(options):
            coords = xyz - o["u"] / 2
            y = expand(coords, r, o["translation"])
            y = np.vstack([y, -y])
            d = distances(y, y, c)
            d[np.kron(np.eye(4), np.ones((13, 13))).astype(bool)] = np.inf
            row = dict(
                model=p.parent.name,
                rank=j,
                near=o["near"],
                median=o["median"],
                matched_elements=correct,
                operation=op_string(r, o["translation"]),
                shortest_inter=d.min(),
            )
            for mode in ["free", "ring"]:
                folder = out / f"{p.parent.name}_{j}_{mode}"
                row[mode] = refine(
                    folder,
                    SOURCE / (p.parent.name + ".res"),
                    c,
                    r,
                    o["translation"],
                    coords,
                    el,
                    mode == "ring",
                )
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(out / "inversion.csv", index=False)


def amplitudes(h, cell, xyz, labels):
    q2 = cell.calculate_1_d2_array(h.astype(np.int32))
    factors = np.array(
        [[gemmi.Element(el).c4322.calculate_sf(v / 4) for el in ("C", "O")] for v in q2]
    )
    return (
        (factors[:, (np.array(labels) == "O").astype(int)])
        * np.exp(2j * np.pi * h @ xyz.T)
    ).sum(axis=1)


def validate(out):
    rows = []
    all_scores = []
    for folder in sorted(out.glob("fold[0-9]")):
        path = folder / "monoclinic_a.res"
        c, r, t, x, labels = read(path)
        a = max(origins(x, r, t, c), key=lambda d: d["score"])
        xyz = expand(x, r, t)
        raw = pd.read_csv(folder / "held_out.csv")
        keys = raw[HKL].to_numpy()
        if "a'=c, b'=-b, c'=a" in path.read_text():
            keys = swap_axes(keys)
        elif "Orientation as input" not in path.read_text():
            raise ValueError(path)
        q = np.sqrt(c.calculate_1_d2_array(keys.astype(np.int32)))
        # Average the two densities related by inversion about u/2.
        f = amplitudes(keys, c, xyz - a["u"] / 2, np.tile(labels, 2))
        raw["q"] = q
        raw["initial"] = abs(f) ** 2
        raw["inversion"] = f.real**2
        raw["fold"] = folder.name
        rows.append(
            dict(
                fold=folder.name,
                operation=op_string(r, a["translation"]),
                sites=len(xyz),
                near=a["near"],
                median=a["median"],
                held=len(raw),
            )
        )
        all_scores.append(raw)
    df = pd.concat(all_scores, ignore_index=True)
    if df.duplicated(HKL).any() or len(df) != len(pd.read_csv(SOURCE / "merging.csv")):
        raise ValueError("Incomplete split")
    df.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)
    stats = []
    for zone, m in [
        ("all", df.q > 0),
        ("d>=1.2", df.q <= 1 / 1.2),
        ("d<1.2", df.q > 1 / 1.2),
    ]:
        for name in ["initial", "inversion"]:
            v = df[m].copy()
            # Rank within each shell to separate contrast from radial decay.
            ranks = v.groupby(np.floor(10 * v.q))[["mean", name]].rank(pct=True)
            stats.append(
                dict(
                    zone=zone,
                    model=name,
                    n=len(v),
                    rank_cc=ranks["mean"].corr(ranks[name]),
                    cc=v["mean"].corr(v[name]),
                    median_fold=ranks["mean"]
                    .groupby(v.fold)
                    .corr(ranks[name])
                    .median(),
                )
            )
    pd.DataFrame(stats).to_csv(out / "validation.csv", index=False)


def chemistry():
    graph = nx.cycle_graph(6)
    graph.add_edges_from([(0, 6), (6, 7), (6, 8), (1, 9), (9, 10), (10, 11), (10, 12)])
    elements = np.array(["O" if i in (7, 8, 9, 11) else "C" for i in range(13)])
    return graph, elements


def complete(cell, r, t, x):
    # Group sites related by symmetry inferred from training data alone.
    graph, el = chemistry()
    y = expand(x, r, t)
    points = np.vstack([y, -y])
    n = len(x)
    dist = distances(x, points, cell).reshape(n, 4, n).min(axis=1)
    best = None
    for limit in (0.65, 0.80, 0.95):
        reps = []
        for ids in nx.connected_components(nx.from_numpy_array(dist < limit)):
            ids = sorted(ids)
            anchor = x[ids[0]]
            others = points.reshape(4, n, 3)[:, ids, :]
            ds = distances(anchor[None], others.reshape(-1, 3), cell).reshape(4, -1)
            offset = others[ds.argmin(axis=0), np.arange(len(ids))] - anchor
            reps.append(anchor + (offset - np.rint(offset)).mean(axis=0))
        if len(reps) < 13:
            continue
        reps = np.array(reps)
        extended = expand(reps, r, t)
        extended = np.vstack([extended, -extended]).reshape(4, -1, 3)
        d = (
            distances(reps, extended.reshape(-1, 3), cell)
            .reshape(len(reps), 4, -1)
            .min(axis=1)
        )
        adj = nx.from_numpy_array((d > 0.85) & (d < 1.95))
        for mapping in nx.isomorphism.GraphMatcher(
            adj, graph
        ).subgraph_monomorphisms_iter():
            idx = np.argsort(list(mapping.values()))
            idx = np.array(list(mapping.keys()))[idx]
            coords = reps[idx].copy()
            for a, b in nx.bfs_edges(graph, 0):
                offsets = extended[:, idx[b], :] - coords[a]
                offsets -= np.rint(offsets)
                coords[b] = (
                    coords[a]
                    + offsets[
                        np.linalg.norm(
                            offsets @ np.array(cell.orth.mat).T, axis=1
                        ).argmin()
                    ]
                )
            xyz = coords @ np.array(cell.orth.mat).T
            bonds = np.array([np.linalg.norm(xyz[i] - xyz[j]) for i, j in graph.edges])
            if bonds.max() > 1.95:
                continue
            loss = (
                np.sum((bonds - 1.4) ** 2)
                + np.linalg.svd(xyz[:6] - xyz[:6].mean(axis=0), compute_uv=False)[-1]
                ** 2
            )
            if best is None or loss < best[0]:
                best = loss, coords, el
    return best


def refined(folder):
    lines = (folder / "model.res").read_text().split("HKLF")[0].splitlines()
    atoms = [line.split() for line in lines if re.match(r"^[CO]\d+\s+\d+\s", line)]
    if len(atoms) != 13:
        raise ValueError(folder)
    return (
        np.array([a[2:5] for a in atoms], float),
        np.array([a[0][0] for a in atoms]),
        np.array([float(a[6]) for a in atoms]),
    )


def validate_fragments(out):
    scores = pd.read_csv(out / "predictions.csv")
    scores["fragment"] = np.nan
    rows = []
    for folder in sorted(out.glob("fold[0-9]")):
        path = folder / "monoclinic_a.res"
        c, r, t, x, labels = read(path)
        a = max(origins(x, r, t, c), key=lambda d: d["score"])
        t = a["translation"]
        m = complete(c, r, t, x - a["u"] / 2)
        row = dict(fold=folder.name, found=m is not None)
        if m is not None:
            loss, coords, el = m
            dest = folder / "fragment"
            row["r1"] = refine(dest, path, c, r, t, coords, el, True)
            swapped = coords.copy()
            swapped[[11, 12]] = coords[[12, 11]]
            alternative = folder / "alternative"
            row["alternate_r1"] = refine(alternative, path, c, r, t, swapped, el, True)
            row["selected"] = (
                "alternative" if row["alternate_r1"] < row["r1"] else "fragment"
            )
            x, labels, u = refined(folder / row["selected"])
            y = expand(x, r, t)
            mask = scores.fold == folder.name
            keys = scores.loc[mask, HKL].to_numpy()
            if "a'=c, b'=-b, c'=a" in path.read_text():
                keys = swap_axes(keys)
            else:
                raise ValueError(path)
            scores.loc[mask, "fragment"] = (
                abs(amplitudes(keys, c, np.vstack([y, -y]), np.tile(labels, 4))) ** 2
            )
            row["npd"] = sum(u <= 0)
        rows.append(row)
        print(row, flush=True)
    scores.to_csv(out / "fragments.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "reconstructions.csv", index=False)


def identify(r, t):
    ops = gemmi.GroupOps(
        [gemmi.Op("x,y,z"), gemmi.Op("-x,-y,-z"), gemmi.Op(op_string(r, t).lower())]
    )
    ops.add_missing_elements()
    sg = gemmi.find_spacegroup_by_ops(ops)
    if sg is None:
        raise ValueError("Unrecognized space group")
    return sg


def export(out):
    folder = out / "monoclinic_a_0_ring"
    x, labels, u = refined(folder)
    c, r, t, start, _ = read(SOURCE / "monoclinic_a/test.res")
    o = max(origins(start, r, t, c), key=lambda d: d["score"])
    sg = identify(r, o["translation"])
    doc = gemmi.cif.Document()
    block = doc.add_new_block("aspirin_candidate_no_hydrogens")
    for key, value in zip(
        [
            "length_a",
            "length_b",
            "length_c",
            "angle_alpha",
            "angle_beta",
            "angle_gamma",
        ],
        c.parameters,
    ):
        block.set_pair("_cell_" + key, str(value))
    block.set_pair("_space_group_name_H-M_alt", gemmi.cif.quote(sg.hm))
    block.set_pair("_space_group_IT_number", str(sg.number))
    block.set_pair("_cell_formula_units_Z", "4")
    loop = block.init_loop("_space_group_symop_", ["id", "operation_xyz"])
    for i, op in enumerate(sg.operations(), 1):
        loop.add_row([str(i), gemmi.cif.quote(op.triplet())])
    atom = block.init_loop(
        "_atom_site_",
        [
            "label",
            "type_symbol",
            "fract_x",
            "fract_y",
            "fract_z",
            "occupancy",
            "U_iso_or_equiv",
        ],
    )
    for i, (site, symbol, uiso) in enumerate(zip(x, labels, u), 1):
        atom.add_row([f"{symbol}{i}", str(symbol), *map(str, site), "1", str(uiso)])
    cif = out / "aspirin_candidate_no_H.cif"
    doc.write_file(str(cif))
    structure = gemmi.read_small_structure(str(cif))
    sites = structure.get_all_unit_cell_sites()
    xyz = np.array([list(a.fract) for a in sites])
    el = np.array([s.element.name for s in sites])
    d = distances(xyz, xyz, c)
    np.fill_diagonal(d, np.inf)
    graph, elem = chemistry()
    for i, e in enumerate(elem):
        graph.nodes[i]["el"] = e
    adj = nx.from_numpy_array(d < 1.75)
    for i, e in enumerate(el):
        adj.nodes[i]["el"] = e
    parts = list(nx.connected_components(adj))
    if len(parts) != 4 or not all(
        nx.is_isomorphic(
            graph, adj.subgraph(p), node_match=lambda a, b: a["el"] == b["el"]
        )
        for p in parts
    ):
        raise ValueError("Inconsistent connectivity in the CIF")
    bonds = [
        dict(
            a=elem[i] + str(i + 1),
            b=elem[j] + str(j + 1),
            distance=distances(x, x, c)[i, j],
        )
        for i, j in graph.edges
    ]
    pd.DataFrame(bonds).to_csv(out / "bonds.csv", index=False)
    checks = []
    selected = pd.read_csv(out / "reconstructions.csv").set_index("fold")
    df = pd.read_csv(out / "fragments.csv")
    df["geometry"] = np.nan
    geometry = []
    for f in sorted(out.glob("fold[0-9]")):
        path = f / "monoclinic_a.res"
        cell, rot, tr, raw, _ = read(path)
        center = max(origins(raw, rot, tr, cell), key=lambda a: a["score"])
        if "a'=c, b'=-b, c'=a" not in path.read_text():
            raise ValueError(path)

        # Favor a shorter C=O bond than the C–C bond in the acetyl group.
        def difference(folder):
            coords, _, _ = refined(folder)
            d = distances(coords, coords, cell)
            return d[10, 11] - d[10, 12]

        choice = min([f / "fragment", f / "alternative"], key=difference)
        geometry.append((f.name + "_" + choice.name, choice))
        coords, types, _ = refined(choice)
        y = expand(coords, rot, center["translation"])
        mask = df.fold == f.name
        keys = swap_axes(df.loc[mask, HKL].to_numpy())
        df.loc[mask, "geometry"] = (
            abs(amplitudes(keys, cell, np.vstack([y, -y]), np.tile(types, 4))) ** 2
        )
    if df[["fragment", "geometry"]].isna().any().any():
        raise ValueError("Incomplete predictions")
    df.to_csv(out / "chemistry_predictions.csv", index=False)
    for name, p in (
        geometry
        + [("P21_start", out / "monoclinic_b_0_ring")]
        + [
            (f.name, f / selected.loc[f.name, "selected"])
            for f in sorted(out.glob("fold[0-9]"))
            if selected.loc[f.name, "found"]
        ]
    ):
        if not (p / "model.res").exists():
            continue
        y, e, _ = refined(p)
        if name == "P21_start":
            y = swap_axes(y)
        positions = np.vstack(
            [[op.apply_to_xyz(a) for a in y] for op in sg.operations()]
        )
        best = np.inf
        untyped = np.inf
        for shift in product([0.0, 0.5], repeat=3):
            cost = distances(xyz, positions + shift, c)
            i, j = linear_sum_assignment(cost**2)
            untyped = min(untyped, float(np.sqrt((cost[i, j] ** 2).mean())))
            i, j = linear_sum_assignment(cost**2 + 100 * (el[:, None] != np.tile(e, 4)))
            best = min(best, float(np.sqrt((cost[i, j] ** 2).mean())))
        checks.append(dict(model=name, rms_A=best, untyped_rms_A=untyped))
    pd.DataFrame(checks).to_csv(out / "positions.csv", index=False)

    scores = []
    for name, part in [
        ("all", df),
        ("d>=1.2", df[df.q <= 1 / 1.2]),
        ("d<1.2", df[df.q > 1 / 1.2]),
    ]:
        ranks = part.groupby(np.floor(10 * part.q))[
            ["mean", "initial", "inversion", "fragment", "geometry"]
        ].rank(pct=True)
        scores.append(
            dict(zone=name, n=len(part), **ranks.corr()["mean"].drop("mean").to_dict())
        )
    pd.DataFrame(scores).to_csv(out / "validation_molecule.csv", index=False)
    print(sg.hm, len(sites), [len(m) for m in parts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    prepare(out)
    full(out)
    validate(out)
    validate_fragments(out)
    export(out)
