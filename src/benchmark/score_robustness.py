"""Score the first SHELXT solution after each search has finished."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.benchmark.hkl_check import check, INS
from src.benchmark.metrics import digest
from src.benchmark.robustness import MODES, plan
from src.benchmark.structure import align, sites
from src.diffraction.structure.screen_score import model, orientation, check_training

COUNTS = ["frames", "changed", "reflections", "matches"]


def validated_group(text):
    lines = text.strip().splitlines()
    if (
        not lines
        or lines[-2:] != ["HKLF 4", "END"]
        or sum(s.startswith("HKLF") for s in lines) != 1
        or lines.count("END") != 1
        or sum(s.startswith("TITL") for s in lines) != 1
    ):
        raise ValueError("Malformed or multiple solution blocks")
    group = lines[0].split()[-1]
    if group != "P2(1)/c" or "SFAC C O H" not in lines:
        return group
    start = lines.index("PLAN 20") + 1
    atoms = lines[start:-2]
    if any(
        not re.fullmatch(r"[CO][0-9A-Z]+", s.split()[0])
        or len(s.split()) != 8
        or s.split()[1] != str("CO".index(s[0]) + 1)
        for s in atoms
        if s.strip()
    ) or any(not s.strip() for s in atoms):
        raise ValueError("Invalid atom record")
    if len(atoms) != len(model(text)[2]):
        raise ValueError("Inconsistent atom count")
    if not np.isfinite(np.array([s.split()[2:] for s in atoms], float)).all():
        raise ValueError("Nonfinite atom record")
    return group


def evaluate(text, reference):
    group = validated_group(text)
    result = dict(group=group)
    if group != "P2(1)/c":
        return dict(**result, status="other_group")
    if "SFAC C O H" not in text.splitlines():
        return dict(**result, status="other_elements")
    cell, x, el, occ, _ = model(text)
    if x.shape != (4, 13, 3) or not (occ == 1).all():
        return dict(**result, status="site_count_or_occupancy")
    rc, y, labels = reference
    if not np.allclose(
        sorted(cell.parameters[:3]), sorted(rc.parameters[:3]), atol=0.01
    ) or not np.allclose(cell.parameters[3:], rc.parameters[3:], atol=0.01):
        raise ValueError("Cell mismatch")
    fit = align(rc, x.reshape(-1, 3), np.tile(el, 4), y, labels)
    matches = fit["element_matches"]
    rmsd = fit["rmsd_A"]
    if not np.isfinite(rmsd):
        raise ValueError("Nonfinite displacement")
    status = "geometry" if rmsd > 0.2 else "labels" if matches != 52 else "complete"
    return dict(**result, status=status, matches=matches, rmsd_A=rmsd)


def solution_text(folder, payload):
    if (folder / "input.hkl").read_bytes() != payload or (
        folder / "input.ins"
    ).read_text() != INS:
        raise ValueError("Solver input mismatch")
    if "SHELXT finished" not in (folder / "input.log").read_text():
        raise ValueError("Incomplete log")
    path = folder / "input_a.res"
    if not path.exists():
        return None
    text = path.read_text()
    hkl = path.with_suffix(".hkl")
    h = np.array(
        [[int(row[k : k + 4]) for k in (0, 4, 8)] for row in payload.splitlines()[:-1]]
    )
    check_training(hkl, orientation(text, h))
    lines = hkl.read_bytes().splitlines()
    footer = lines[len(h) + 1 :]
    if (
        len(footer) != 2
        or footer[0]
        or not re.fullmatch(
            rb"_computing_structure_solution\s+'SHELXT 2018/2 \(Sheldrick, 2018\)'",
            footer[1],
        )
    ):
        raise ValueError("Unexpected HKL footer")
    check(b"\n".join(lines[: len(h) + 1]))
    return text


def score(folder, payload, reference):
    text = solution_text(folder, payload)
    if text is None:
        return dict(status="no_solution")
    return evaluate(text, reference)


def save(rows, out):
    table = pd.DataFrame(rows).reindex(
        columns=[
            "case",
            "mode",
            "width",
            "power",
            *COUNTS,
            "group",
            "rmsd_A",
            "status",
            "error",
        ]
    )
    for col in COUNTS:
        table[col] = table[col].astype("Int64")
    out.mkdir(parents=True)
    table.to_csv(out / "scores.csv", index=False)
    read = pd.read_csv(out / "scores.csv", dtype={col: "Int64" for col in COUNTS})
    pd.testing.assert_frame_equal(table[COUNTS], read[COUNTS])
    read[read.status != "complete"].to_csv(out / "rejections.csv", index=False)
    return read


def report(root, ref, out):
    reference = sites(ref)
    metadata = json.loads((root / "plan.json").read_text())
    cases = metadata["cases"]
    if cases != [list(case) for case in plan(cases[-1][1])]:
        raise ValueError("Unrecognized draw plan")
    rows = []
    for name, files, w, b in cases:
        dest = root / name
        stats = json.loads((dest / "status.json").read_text())
        if sorted(pd.read_csv(dest / "choices.csv").file) != files:
            raise ValueError("Unexpected selection")
        payload = (dest / "monoclinic.hkl").read_bytes()
        count = check(payload)
        for mode in MODES:
            record = stats[mode]
            if "error" in record:
                result = dict(status="solver_error", error=record["error"])
            else:
                if record["sha256"] != digest(dest / "monoclinic.hkl"):
                    raise ValueError("HKL digest mismatch")
                try:
                    result = score(dest / mode, payload, reference)
                except (ValueError, StopIteration, IndexError, OSError) as exc:
                    result = dict(status="invalid_output", error=repr(exc))
            rows.append(
                dict(
                    case=name,
                    mode=mode,
                    width=w,
                    power=b,
                    frames=len(files),
                    changed=stats["changed"],
                    reflections=count,
                    **result,
                )
            )
    table = save(rows, out)
    (out / "reference.sha256").write_text(digest(ref))
    print(table.groupby([table["case"].str[:4], "mode", "status"]).size())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "ref", "out"]:
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report(args.root, args.ref, args.out)
