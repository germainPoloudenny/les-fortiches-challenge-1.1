"""Integrate positions accessible under precession without an atomic model."""

import argparse
import io
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

from src.diffraction.validation.cc_half import load_case, split, scores
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.validation.simulation import direct, reciprocal
from src.diffraction.intensities.partiality import excitation
from src.diffraction.structure.reflections import canonical, swap_axes, observations, frame_means, half_summary
from src.diffraction.validation.thresholds import run_shelxt, coverage

ROOT = Path("results")
BASE = ROOT / "reindexing"
REF = BASE / "thresholds" / "12"
LIMIT = 1.15
limits = np.ceil(LIMIT * np.linalg.norm(direct, axis=1)).astype(int)
keys = np.indices(2 * limits + 1).reshape(3, -1).T - limits
grid = keys[
    (np.linalg.norm(keys @ reciprocal, axis=1) < LIMIT)
    | (np.linalg.norm(swap_axes(keys) @ reciprocal, axis=1) < LIMIT)
]
grid = grid[np.any(grid != 0, axis=1)]
dy, dx = np.mgrid[-7:8, -7:8].reshape(2, -1)
disk = dx**2 + dy**2 <= 16
ring = (dx**2 + dy**2 >= 25) & (dx**2 + dy**2 <= 49)


def visible(q):
    offset, radius = excitation(q)
    return abs(offset) <= radius


def aperture(image, xy):
    x, y = np.rint(xy).astype(int).T
    inside = (x >= 7) & (y >= 7) & (x < image.shape[1] - 7) & (y < image.shape[0] - 7)
    if not inside.all():
        raise ValueError("Aperture extends beyond the detector")
    patches = image[y[:, None] + dy, x[:, None] + dx].astype(float)
    bg = patches[:, ring]
    n = disk.sum()
    signal = patches[:, disk].sum(axis=1) - n * bg.mean(axis=1)
    # Estimate local noise without calibrating detector gain.
    sigma = np.sqrt(
        n * (1 + n / ring.sum()) * np.maximum(1, bg.var(axis=1, ddof=1))
        + np.maximum(signal, 0)
    )
    return signal, sigma


def extract(
    raw, *, options=None, initial=ROOT / "initial", archive_path="data/raw.zip"
):
    frames = pd.read_csv(initial / "frames.csv").set_index("file")
    peaks = pd.read_csv(initial / "peaks.csv").groupby("file")
    if options is None:
        opts = (
            pd.read_csv(BASE / "orientations.csv")
            .query("rank==1")
            .set_index("file", verify_integrity=True)
        )
    else:
        opts = options.set_index("option", verify_integrity=True)
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        paths = {Path(key).name: key for key in archive.namelist()}
        for name, g in raw.groupby("file"):
            image = tifffile.imread(io.BytesIO(archive.read(paths[name])))
            groups = g.groupby("option") if options is not None else [(name, g)]
            for key, subset in groups:
                o = opts.loc[key]
                if o.spots != len(subset) or (options is not None and o.file != name):
                    raise ValueError(key)
                rotation = np.array(
                    [[o[f"r{i}{j}"] for j in range(3)] for i in range(3)]
                )
                center = frames.loc[name, ["center_x", "center_y"]].values + o[
                    ["dx", "dy"]
                ].to_numpy(dtype=float)
                q = grid @ reciprocal @ rotation
                mask = visible(q)
                xy = q[mask, :2] / o.calibration + center
                safe = ((xy >= 7) & (xy < np.array(image.shape[::-1]) - 8)).all(axis=1)
                xy = xy[safe]
                hkl = grid[mask][safe]
                counts, sigma = aperture(image, xy)
                nearest = cKDTree(peaks.get_group(name)[["x", "y"]]).query(xy)[0]
                table = pd.DataFrame(hkl, columns=HKL)
                matched = pd.MultiIndex.from_frame(table).isin(
                    pd.MultiIndex.from_frame(subset[HKL])
                )
                records.append(
                    table.assign(
                        file=name,
                        x=xy[:, 0],
                        y=xy[:, 1],
                        counts=counts,
                        sigma=sigma,
                        nearest=nearest,
                        matched=matched,
                    )
                )
                if options is not None:
                    records[-1]["option"] = key
    return pd.concat(records, ignore_index=True)


def variants(raw, pred, swap):
    base = observations(raw, raw.file.map(swap))
    # Use the same scale per frame in all three treatments, including for negative I.
    scales = 100 / base.groupby("file").counts.median()
    measured = pred.copy()
    keys = pred[HKL].to_numpy().copy()
    change = pred.file.map(swap).to_numpy()
    keys[change] = swap_axes(keys[change])
    measured[HKL] = canonical(keys)
    measured["q"] = np.linalg.norm(keys @ reciprocal, axis=1)
    measured["I"] = measured.counts * measured.file.map(scales)
    if "sigma" in measured:
        measured["noise"] = measured.sigma * measured.file.map(scales)
    measured = measured[measured.q < LIMIT]
    if not np.isfinite(measured.I).all():
        raise ValueError("Missing scale factor")
    extra = measured[(measured.nearest > 7) & ~measured.matched]
    cols = ["file", *HKL, "I", "q"]
    return dict(
        reference=base[cols],
        prediction=measured[cols + (["noise"] if "noise" in measured else [])],
        addition=pd.concat([base[cols], extra[cols]], ignore_index=True),
    )


def half(raw, pred, files):
    df = raw[raw.file.isin(files)]
    rms, prior, data = axis_inputs(df)
    axes, _ = choose_axes(rms, prior, data)
    parts = variants(
        df, pred[pred.file.isin(files)], pd.Series(axes < 0, index=rms.index)
    )
    return {k: half_summary(d) for k, d in parts.items()}


def batch(task):
    out, trials = task
    raw, archive, _ = load_case("multi_12")
    pred = pd.read_csv(out / "measurements.csv", float_precision="round_trip")
    records = []
    for trial in trials:
        a, b = [half(raw, pred, files) for files in split(archive.index, trial)]
        common = a["reference"].index
        for group in [a, b]:
            for table in group.values():
                common = common.intersection(table.index)
        seen = a["reference"].index.union(b["reference"].index)
        for label in ("prediction", "addition"):
            new = a[label].index.intersection(b[label].index).difference(seen)
            records.extend(
                dict(trial=trial, model=label, scope="no_indexed_peak", **r)
                for r in scores(a[label].loc[new], b[label].loc[new])
            )
        for label in a:
            for scope, left, right in [
                ("all", a[label], b[label]),
                ("intersection", a[label].loc[common], b[label].loc[common]),
            ]:
                records.extend(
                    dict(trial=trial, model=label, scope=scope, **r)
                    for r in scores(left, right)
                )
    return records


def export(obs, path):
    # Average each index per frame before estimating the spread across frames.
    frames = frame_means(obs)
    table = frames.groupby(level=HKL).agg(["mean", "std", "size"])
    # For single observations, use the typical spread in the same resolution shell.
    q = np.linalg.norm(table.index.to_frame(index=False).values @ reciprocal, axis=1)
    bins = np.floor(q * 4)
    floor = table["std"].groupby(bins).transform("median")
    table["sigma"] = table["std"].fillna(floor).clip(lower=0.01) / np.sqrt(
        table["size"]
    )
    if not np.isfinite(table.sigma).all():
        raise ValueError("Could not estimate the spread")
    write_hkl(table, path)
    return dict(
        measurements=len(obs),
        multiple_frames=int((table["size"] >= 2).sum()),
        **{k.replace("observed", "sampled"): v for k, v in coverage(obs).items()},
    )


def write_hkl(table, path, *, instructions=None):
    table.to_csv(path / "merging.csv")
    if instructions is None:
        shutil.copyfile(REF / "monoclinic.ins", path / "monoclinic.ins")
    else:
        (path / "monoclinic.ins").write_text(instructions)
    with (path / "monoclinic.hkl").open("x") as f:
        for (h, k, ell), r in table.iterrows():
            line = f"{h:4d}{k:4d}{ell:4d}{r['mean']:8.2f}{max(0.01,r.sigma):8.2f}"
            if len(line) != 28:
                raise ValueError(line)
            f.write(line + "\n")
        f.write("   0   0   0    0.00    0.00\n")


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    raw, archive, _ = load_case("multi_12")
    pred = extract(raw)
    pred.to_csv(out / "measurements.csv", index=False)
    print(len(pred), pred.file.nunique(), flush=True)
    with ProcessPoolExecutor(10) as pool:
        jobs = [pool.submit(batch, (out, range(i, i + 10))) for i in range(0, 100, 10)]
        stats = []
        with ThreadPoolExecutor(2) as solver:
            runs = []
            for label, obs in variants(raw, pred, archive).items():
                path = out / label
                path.mkdir()
                stats.append(dict(model=label, **export(obs, path)))
                runs.append(solver.submit(run_shelxt, path))
            for row, run in zip(stats, runs):
                row["shelxt"] = run.result()
                print(row, flush=True)
            pd.DataFrame(stats).to_csv(out / "coverage.csv", index=False)
        df = pd.DataFrame([row for job in jobs for row in job.result()])
    df.to_csv(out / "splits.csv", index=False)
    summary = df.groupby(["scope", "model", "shell"]).agg(
        n=("cc_half", "count"),
        common=("common", "median"),
        cc_half=("cc_half", "median"),
        p05=("cc_half", lambda x: x.quantile(0.05)),
        p95=("cc_half", lambda x: x.quantile(0.95)),
        cc_median=("cc_median", "median"),
        cc_trim=("cc_trim", "median"),
    )
    summary.to_csv(out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
