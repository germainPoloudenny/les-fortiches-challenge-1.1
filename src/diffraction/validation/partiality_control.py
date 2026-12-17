"""Simulate a fixed incident dose with noise, distortion and 35% loss."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.diffraction.validation.positive_control import crystal, ideal_table, inspect, render, solve
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.intensities.merging import estimate, hybridize
from src.diffraction.intensities.integration import variants, write_hkl
from src.diffraction.intensities.partiality import correct as corrected, excitation
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.validation.simulation import reciprocal

WIDTHS = (0.004, 0.001, 0.00055, 0.00025, 0.00005)


def simulate(out, uniform=False):
    out.mkdir(parents=True, exist_ok=False)
    for width in WIDTHS:
        folder = out / f"{width:.5f}"
        folder.mkdir()
        render(folder, ("missing",), width=width, uniform=uniform)


def merge(raw, pred, swap):
    obs = variants(raw, pred, swap)["prediction"]
    table = hybridize(estimate(obs)[0])
    result = table[["direct", "err_direct", "size"]].copy()
    result.columns = ["mean", "sigma", "size"]
    return result


def synthetic(source, out, uniform):
    ref = ideal_table(crystal())
    rows = []
    for width in WIDTHS:
        path = source / f"{width:.5f}" / "missing"
        raw = pd.read_csv(path / "candidates.csv")
        pred = pd.read_csv(path / "measurements.csv", float_precision="round_trip")
        stats = pd.read_csv(path / "frames.csv").set_index("file")
        # Scaling requires at least three frames per common reflection.
        if raw.file.nunique() < 3:
            rows.append(
                dict(
                    width=width,
                    mode="uniform" if uniform else "raw",
                    frames=len(stats),
                    indexed=raw.file.nunique(),
                    assigned=len(raw),
                    status="insufficient_frames",
                )
            )
            continue
        rms, prior, data = axis_inputs(raw)
        axes, _ = choose_axes(rms, prior, data)
        swap = pd.Series(axes < 0, index=rms.index)
        d = stats.loc[swap.index]
        correct = np.where(swap, d.swap, d.same).sum() / d.assigned.sum()
        for label in ["uniform"] if uniform else ["raw", "corrected"]:
            try:
                table = merge(
                    raw, pred if label != "corrected" else corrected(pred, width), swap
                )
            except ValueError as exc:
                if str(exc) != "No common reflection is strong enough":
                    raise
                rows.append(
                    dict(
                        width=width,
                        mode=label,
                        frames=len(stats),
                        indexed=len(d),
                        assigned=len(raw),
                        correct=correct,
                        status="insufficient_overlap",
                    )
                )
                continue
            target = out / f"{label}_{width:.5f}"
            status = solve(target, table)
            result = inspect(target, crystal())
            if status != "no_group" and result["model"] == "none":
                raise RuntimeError(target)
            q = np.linalg.norm(
                table.index.to_frame(index=False).values @ reciprocal, axis=1
            )
            rows.append(
                dict(
                    width=width,
                    mode=label,
                    frames=len(stats),
                    indexed=len(d),
                    assigned=d.assigned.sum(),
                    correct=correct,
                    unique=len(table),
                    cc=table["mean"].corr(ref["mean"]),
                    cc_high=table["mean"][q > 1 / 1.2].corr(ref["mean"]),
                    status=status,
                    **result,
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(
        out / ("uniform.csv" if uniform else "simulation.csv"), index=False
    )


def experiment(out, widths=(None, *WIDTHS)):
    source = Path("results/precession")
    choice = pd.read_csv(source / "selected/choices.csv").set_index("file")

    def selected(name):
        df = pd.read_csv(source / name, float_precision="round_trip")
        return df[df.option == df.file.map(choice.option)].copy()

    raw = selected("indices.csv")
    pred = selected("measurements.csv")
    rotations = selected("orientations.csv").set_index("file")
    matrices = rotations.loc[
        pred.file, [f"r{i}{j}" for i, j in np.ndindex(3, 3)]
    ].values.reshape(-1, 3, 3)
    q = np.einsum("ni,nij->nj", pred[HKL].values @ reciprocal, matrices)
    pred["offset"], pred["radius"] = excitation(q)
    if set(raw.file) != set(choice.index) or set(pred.file) != set(choice.index):
        raise ValueError("Incompatible frames")
    rows = []
    for width in widths:
        table = merge(
            raw, pred if width is None else corrected(pred, width), choice.swap
        )
        target = out / ("real_raw" if width is None else f"real_{width:.5f}")
        target.mkdir()
        write_hkl(table, target)
        rows.append(
            dict(
                width=width,
                frames=len(choice),
                unique=len(table),
                status=run_shelxt(target),
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "experiment.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    for uniform in (False, True):
        source = out / ("attenuation" if uniform else "partiality")
        simulate(source, uniform)
        synthetic(source, out, uniform)
    experiment(out)
