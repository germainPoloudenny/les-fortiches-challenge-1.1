"""Run the first-solution protocol in an isolated folder, then validate it."""

import json
from pathlib import Path
import shutil
import subprocess

import gemmi
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.benchmark.hkl_check import INS, check, trial
from src.benchmark.metrics import digest
from src.benchmark.score_robustness import evaluate, solution_text, validated_group
from src.benchmark.structure import align, sites
from src.diffraction.structure.screen_score import model
from src.diffraction.structure.symmetry import distances


def availability():
    return dict(available=bool(shutil.which("shelxt")), instructions=INS)


def candidate(text, path):
    lines = text.splitlines()
    if [r for r in lines if r.startswith(("LATT", "SYMM"))] != [
        "LATT  1",
        "SYMM -X, 1/2+Y, 1/2-Z",
    ]:
        raise ValueError("Unexpected symmetry operators")
    cell, *_ = model(text)
    tags = "length_a length_b length_c angle_alpha angle_beta angle_gamma".split()
    out = ["data_input_a"] + [
        f"_cell_{tag} {value}" for tag, value in zip(tags, cell.parameters)
    ]
    out += [
        "_symmetry_space_group_name_H-M 'P 1 21/c 1'",
        "_space_group_IT_number 14",
        "loop_",
    ]
    out += [
        "_atom_site_" + k
        for k in "label type_symbol fract_x fract_y fract_z occupancy U_iso_or_equiv".split()
    ]
    for row in lines[lines.index("PLAN 20") + 1 : -2]:
        a = row.split()
        out.append(" ".join([a[0], a[0][0], *a[2:5], "1", a[6]]))
    path.write_text("\n".join(out) + "\n", encoding="ascii")


def compare_solution(folder, text, report):
    source = json.loads(Path(__file__).with_name("structure.json").read_text())
    cell = gemmi.UnitCell(11.429, 6.597, 11.395, 90, 95.75, 90)
    atoms = source["atoms"]
    frac = np.array([a["xyz"] for a in atoms]) @ np.array(cell.frac.mat).T
    y = np.vstack(
        [
            [op.apply_to_xyz(p) for p in frac]
            for op in gemmi.SpaceGroup("P 21/c").operations()
        ]
    )
    labels = np.tile([a["label"][0] for a in atoms], 4)
    score = evaluate(text, (cell, y, labels))
    report.update(score)
    if score["status"] not in ("complete", "geometry", "labels"):
        return None
    path = folder / "candidate.cif"
    candidate(text, path)
    _, x, elements = sites(path)
    fit = align(cell, x, elements, y, labels)
    if (
        abs(fit["rmsd_A"] - score["rmsd_A"]) > 1e-9
        or fit["element_matches"] != score["matches"]
    ):
        raise ValueError("CIF and RES comparisons differ")
    report["alignment"] = fit
    if score["status"] != "complete":
        return None
    if fit["swap_ac"]:
        x = x[:, [2, 1, 0]]
    x = x * [1, fit["sign_b"], 1] + fit["shift"]
    i, j = linear_sum_assignment(distances(x, y, cell) ** 2)
    d = x[i[np.argsort(j)]][: len(atoms)] - frac
    xyz = (frac + d - np.rint(d)) @ np.array(cell.orth.mat).T
    return dict(
        atoms=[
            dict(label=a["label"], xyz=a["xyz"], solution=q.tolist())
            for a, q in zip(atoms, xyz, strict=True)
        ],
        bonds=source["bonds"],
        group="P2₁/c",
        alignment=fit,
        sha256={
            "ACSALA33": source["sha256"]["ACSALA33"],
            **{n: digest(folder / n) for n in ("input.hkl", "input_a.res")},
        },
    )


def solve(folder: Path, payload: bytes):
    report = dict(reflections=check(payload), status="failed", excluded={})
    overlay = None
    try:
        report["trial"] = trial(folder, payload, "wide", 4, timeout=180)
        for path in sorted(folder.glob("input_*.res")):
            if path.name != "input_a.res":
                report["excluded"][path.name] = "Only the first solution is evaluated."
        text = solution_text(folder, payload)
        if text is None:
            report["status"] = "no_solution"
        else:
            validated_group(text)
            overlay = compare_solution(folder, text, report)
    except (
        ValueError,
        RuntimeError,
        IndexError,
        StopIteration,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
    if overlay is None and (folder / "input_a.res").exists():
        report["excluded"]["input_a.res"] = report.get("error", report["status"])
    names = [
        "input.hkl",
        "input.ins",
        "input.log",
        "input_a.res",
        "input_a.hkl",
        "candidate.cif",
    ]
    files = {
        n: (folder / n).read_text(errors="replace")
        for n in names
        if (folder / n).is_file()
    }
    report["sha256"] = {n: digest(folder / n) for n in files}
    if overlay:
        report["sha256"]["ACSALA33"] = overlay["sha256"]["ACSALA33"]
    files["comparison.json"] = json.dumps(report, indent=2, allow_nan=False)
    (folder / "comparison.json").write_text(files["comparison.json"])
    return dict(
        model=overlay, files=files, status=report["status"], error=report.get("error")
    )
