"""Summarize completed and verified local runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def read_run(root: Path, selector: str) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)?", selector):
        raise ValueError(f"Invalid run selector {selector}")
    name, _, selected = selector.partition("/")
    folder = root / name
    candidates = (
        sorted(folder.glob("*/metrics.json"))
        if not selected
        else [folder / selected / "metrics.json"]
    )
    if not candidates:
        raise FileNotFoundError(f"No completed runs for {selector}")
    path = candidates[-1]
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["pipeline"] != name or row["id"] != path.parent.name:
        raise ValueError(f"Mismatched run ID in {path}")
    # Earlier archives used different stage and file names. Keep the ID and
    # source hashes intact so the original experiment remains identifiable.
    params = row.get("params")
    legacy = isinstance(params, dict) and "indexation" in params and "fusion" in params
    if legacy:
        if "indexing" in params or "merging" in params:
            raise ValueError(f"Mixed pipeline formats in {path}")
        params["indexing"] = params.pop("indexation")
        merge = params.pop("fusion")
        params["merging"] = (
            "partiality_control:merge"
            if merge == "controle_partialite:merge"
            else merge
        )
    hkl = path.parent / ("monoclinique.hkl" if legacy else "monoclinic.hkl")
    if hashlib.sha256(hkl.read_bytes()).hexdigest() != row["hkl_sha256"]:
        raise ValueError(f"The HKL file changed after the run in {path.parent}")
    if not math.isfinite(row["cc_half"]) or abs(row["cc_half"]) > 1:
        raise ValueError("Invalid correlation")
    if "candidate_sha256" in row:
        cif = path.parent / "candidate.cif"
        if hashlib.sha256(cif.read_bytes()).hexdigest() != row["candidate_sha256"]:
            raise ValueError(f"Candidate CIF changed in {path.parent}")
    if "rmsd_A" in row:
        if (
            "candidate_sha256" not in row
            or not re.fullmatch("[0-9a-f]{64}", row.get("reference_sha256", ""))
            or not math.isfinite(row["rmsd_A"])
            or row["rmsd_A"] < 0
            or type(row.get("element_matches")) is not int
            or not 0 <= row["element_matches"] <= 52
        ):
            raise ValueError("Invalid reference comparison")
    return row


def compare(rows: list[dict]) -> str:
    keys = (
        "synthetic",
        "input_sha256",
        "protocol",
        "evaluator",
        "trials",
        "selection_sha256",
    )
    for row in rows[1:]:
        for key in keys:
            if row[key] != rows[0][key]:
                raise ValueError(f"Cannot compare runs with different values of {key}")
    references = {r["reference_sha256"] for r in rows if "rmsd_A" in r}
    if len(references) > 1:
        raise ValueError("Cannot compare different reference CIFs")
    kind = "Simulation" if rows[0]["synthetic"] else "Experimental data"
    lines = [
        f"# {kind} · {rows[0]['images']} frames",
        "",
        "| Method | Run | Frames retained | HKL | CC½ | Common reflections | Axis model R1 | Candidate R1 | RMSD (Å) | Elements | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        name = row["pipeline"]
        uid = row["id"]
        r1 = f"{row['r1']:.2%}" if "r1" in row else "—"
        candidate = f"{row['candidate_r1']:.2%}" if "candidate_r1" in row else "—"
        rms = f"{row['rmsd_A']:.4f}" if "rmsd_A" in row else "—"
        elements = f"{row['element_matches']}/52" if "element_matches" in row else "—"
        lines.append(
            f"| {name} | [{uid}](runs/{name}/{uid}/metrics.json) | {row['frames']} | {row['reflections']} | {row['cc_half']:.4f} | {row['common']} | {r1} | {candidate} | {rms} | {elements} | {row['seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"CC½ and the number of common reflections are medians across {len(rows[0]['trials'])} splits. Axis selection used all frames. The common reflections may differ between methods.",
            "R1 measures the fit of the candidate structure. A dash indicates a skipped step. These descriptive results do not validate the structure.",
            "",
        ]
    )
    if references:
        lines.append(
            "RMSD matches 52 non-hydrogen sites by position in the reference cell. The Elements column counts matching labels after alignment. Reference SHA-256 "
            + next(iter(references))
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", nargs="+", required=True)
    args = parser.parse_args()
    root = Path("results")
    report = compare([read_run(root / "runs", s) for s in args.compare])
    with NamedTemporaryFile(
        mode="w", dir=root, encoding="utf-8", delete=False
    ) as stream:
        stream.write(report)
    Path(stream.name).replace(root / "leaderboard.md")
    print(report)


if __name__ == "__main__":
    main()
