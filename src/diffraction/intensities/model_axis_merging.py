"""Re-merge experimental data after reassessing a/c while preserving the original series."""

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

from src.diffraction.axes.model_axes import (
    SOURCE,
    load_case,
    merge,
    write_hkl,
    run_shelxt,
    run,
    sfac,
    read,
    distances,
    refined,
)


def compare(src, out):
    out.mkdir(parents=True)
    raw, pred = load_case("real")
    choices = pd.read_csv(src / "images.csv", index_col="file")
    err = pd.read_csv(src / "predictions.csv")
    altered = err[err.changed].copy()
    for col in ("base", "alt"):
        altered[col] = (altered.contrast - altered[col]).abs()
    report = choices[choices.change].join(
        altered.groupby("file").agg(
            n=("contrast", "size"), mae_base=("base", "mean"), mae_alt=("alt", "mean")
        )
    )
    report.to_csv(out / "suspects.csv")
    table = merge(raw, pred, choices.proposal)
    write_hkl(table, out, instructions=(SOURCE / "monoclinic.ins").read_text())
    if run_shelxt(out) == "no_group":
        raise RuntimeError("No space group found after re-merging")
    if "a'=c, b'=-b, c'=a" not in (out / "monoclinic_a.res").read_text():
        raise ValueError("The coordinate system has changed")
    init = Path("results/symmetry_v2/monoclinic_a_0_ring")
    (out / "model.ins").write_bytes((init / "model.ins").read_bytes())
    (out / "model.hkl").write_bytes((out / "monoclinic_a.hkl").read_bytes())
    folder = run(
        out, out / "electrons", "\n".join(sfac(e, 0.6)[0] for e in "CO"), False
    )
    rows = []
    for label, path in [
        ("initial", Path("results/scattering_v3/total/electrons")),
        ("proposal", folder),
    ]:
        m = re.search(
            r"and\s+([0-9.]+) for all\s+(\d+) data", (path / "model.log").read_text()
        )
        x, _, u = refined(path)
        d = distances(x, x, read(SOURCE / "monoclinic_a.res")[0])
        rows.append(
            dict(mode=label, n=int(m[2]), R1=float(m[1]), CO=d[10, 11], min_U=min(u))
        )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(rows, len(table), len(report), np.sum(report.mae_alt < report.mae_base))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.source, args.output)
