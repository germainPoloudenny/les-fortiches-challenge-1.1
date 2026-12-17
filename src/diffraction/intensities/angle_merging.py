"""Check partiality corrections against the structure using fixed apertures."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from src.diffraction.axes.model_axes import (
    HKL,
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


def solve(path):
    if run_shelxt(path) == "no_group":
        return dict(case=path.name, status="no_group")
    if "a'=c, b'=-b, c'=a" not in (path / "monoclinic_a.res").read_text():
        return dict(case=path.name, status="incompatible_frame")
    init = Path("results/symmetry_v2/monoclinic_a_0_ring")
    (path / "model.ins").write_bytes((init / "model.ins").read_bytes())
    (path / "model.hkl").write_bytes((path / "monoclinic_a.hkl").read_bytes())
    folder = run(
        path, path / "electrons", "\n".join(sfac(e, 0.6)[0] for e in "CO"), False
    )
    return inspect(folder, path.name)


def inspect(folder, label):
    m = re.search(
        r"and\s+([0-9.]+) for all\s+(\d+) data", (folder / "model.log").read_text()
    )
    x, _, u = refined(folder)
    d = distances(x, x, read(SOURCE / "monoclinic_a.res")[0])
    return dict(
        case=label, status="ok", n=int(m[2]), R1=float(m[1]), CO=d[10, 11], min_U=min(u)
    )


def compare(src, out, incremental=False):
    out.mkdir(parents=True)
    raw, pred = load_case("real")
    baseline = Path("results/axis_remerge")
    expected = pd.read_csv(baseline / "merging.csv").set_index(HKL)
    jobs = []
    with ThreadPoolExecutor(4) as pool:
        for folder in sorted(src.glob("0.*")):
            axes = pd.read_csv(folder / "orientations.csv", index_col="file")
            with np.load(folder / "profiles.npz") as data:
                np.testing.assert_array_equal(data["h"], pred[HKL].values)
                np.testing.assert_array_equal(data["files"], pred.file.values)
                for mode in ("incremental",) if incremental else ("fixed", "tilted"):
                    gain = (
                        data["fixed"] / data["tilted"]
                        if incremental
                        else np.median(data[mode]) / data[mode]
                    )
                    adjusted = pred.assign(
                        counts=pred.counts * gain, sigma=pred.sigma * gain
                    )
                    table = merge(raw, adjusted, axes.swap)
                    if not table.index.equals(expected.index):
                        raise ValueError("The reflection set has changed")
                    target = out / (folder.name + "_" + mode)
                    target.mkdir()
                    write_hkl(
                        table,
                        target,
                        instructions=(SOURCE / "monoclinic.ins").read_text(),
                    )
                    jobs.append(pool.submit(solve, target))
        rows = [inspect(baseline / "electrons", "uniform")] + [
            job.result() for job in jobs
        ]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()
    compare(args.source, args.output, args.incremental)
