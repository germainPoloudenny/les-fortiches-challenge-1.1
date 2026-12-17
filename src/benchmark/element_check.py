"""Compare direct and formula-constrained assignments on the same first solutions."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.benchmark.hkl_check import check
from src.benchmark.metrics import digest
from src.benchmark.score_robustness import solution_text, validated_group
from src.benchmark.structure import sites, align
from src.diffraction.structure.electron_labels import MASKS, assign, losses
from src.diffraction.structure.screen_score import model, orientation


def predict(folder):
    payload = (folder / "monoclinic.hkl").read_bytes()
    check(payload)
    status = json.loads((folder / "status.json").read_text())["chem"]
    if status.get("sha256") != digest(folder / "monoclinic.hkl"):
        raise ValueError("Solver input hash mismatch")
    text = solution_text(folder / "chem", payload)
    if text is None:
        raise ValueError("no_solution")
    if validated_group(text) != "P2(1)/c":
        raise ValueError("other_group")
    if "SFAC C O H" not in text.splitlines():
        raise ValueError("other_elements")
    cell, x, el, occ, u = model(text)
    if x.shape != (4, 13, 3) or not (occ == 1).all():
        raise ValueError("site_count_or_occupancy")
    rows = payload.splitlines()[:-1]
    h = orientation(
        text, np.array([[int(row[k : k + 4]) for k in (0, 4, 8)] for row in rows])
    )
    intensity = np.array([float(row[12:20]) for row in rows])
    heights = np.array(
        [
            float(s.split()[-1])
            for s in text.split("PLAN 20\n")[1].split("HKLF")[0].splitlines()
        ]
    )
    peaks = np.full(13, "C")
    peaks[np.argsort(-heights, kind="stable")[:4]] = "O"
    errors = losses(cell, x, h, intensity)
    # A displacement-only control favors smaller U among initially equal labels.
    labels = dict(
        direct=el,
        peaks=peaks,
        electron=assign(errors),
        limited=assign(errors, el),
        displacement=assign(MASKS @ u, el),
    )
    return x, labels


def main(root, ref, out):
    out.mkdir(parents=True)
    records = []
    predictions = {}
    for name in [f"draw{i:03}" for i in range(100)] + [f"grid{i}" for i in range(9)]:
        row = dict(case=name, status="ok")
        try:
            x, labels = predict(root / name)
            predictions[name] = x, labels
            row.update({mode: "".join(a) for mode, a in labels.items()})
        except ValueError as exc:
            row.update(status=str(exc))
        records.append(row)
    data = pd.DataFrame(records)
    data.to_csv(out / "assignments.csv", index=False)
    data[data.status != "ok"].to_csv(out / "rejections.csv", index=False)
    (out / "reference.sha256").write_text(digest(ref))
    cell, y, ref_labels = sites(ref)
    for i, name in enumerate(data.case):
        if name not in predictions:
            continue
        x, labels = predictions[name]
        for mode, el in labels.items():
            fit = align(cell, x.reshape(-1, 3), np.tile(el, 4), y, ref_labels)
            data.loc[i, "rmsd_A"] = fit["rmsd_A"]
            data.loc[i, mode + "_matches"] = fit["element_matches"]
    keys = [key for key in data if key.endswith("_matches")]
    data[keys] = data[keys].astype("Int64")
    data.to_csv(out / "scores.csv", index=False)
    read = pd.read_csv(out / "scores.csv", dtype={key: "Int64" for key in keys})
    pd.testing.assert_frame_equal(data[keys], read[keys])
    d = data.iloc[:100]
    for key in keys:
        print(key, d[key].mean() / 4, ((d[key] == 52) & (d.rmsd_A <= 0.2)).sum())
    print(data.status.value_counts())
    print(data.tail(9).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "ref", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.root, args.ref, args.out)
