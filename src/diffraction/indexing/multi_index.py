"""Search for multiple orientations and fit them jointly to the peaks."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from src.diffraction.indexing.indexing import candidates, assess, assignments, basis
from src.diffraction.validation.simulation import calibration, precession, wavelength


def seeds(points, limit=8):
    batches = list(candidates(points))
    if not batches:
        return
    rotations = np.concatenate(batches)
    scores = np.concatenate(
        [
            assess(rotations[i : i + 1024], points[:40])[0]
            for i in range(0, len(rotations), 1024)
        ]
    )
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        r = rotations[i]
        # A half-turn about b preserves the unit cell.
        if any(
            np.linalg.norm(t - u) < 0.055
            for t in kept
            for u in (r, r * np.array([[-1], [1], [-1]]))
        ):
            continue
        kept.append(r)
        yield r
        if len(kept) >= limit:
            break


def cone_distance(pred):
    """Return the signed distance from the cone in nominal reciprocal-space pixels."""
    offset = (
        pred[:, 2] * np.cos(precession)
        + wavelength * calibration * (pred**2).sum(axis=1) / 2
    )
    width = np.linalg.norm(pred[:, :2], axis=1) * np.sin(precession)
    return np.sign(offset) * np.maximum(0, abs(offset) - width)


def refine_joint(
    rotation, points, *, free_scale=True, cone=False, center=None, scale=1.0
):
    if center is None:
        center = np.zeros(2)
    if not (0.99 - 1e-12 <= scale <= 1.01 + 1e-12) or not np.all(
        np.abs(center) <= 3 + 1e-12
    ):
        raise ValueError("Initial parameters out of bounds")
    scale = np.clip(scale, 0.99, 1.01)
    center = np.clip(center, -3.0, 3.0)
    for _ in range(3):
        _, keys, valid = assess(rotation[None], (points - center) / scale)
        use = valid[0]
        if use.sum() < 6:
            return None
        lattice = keys[0, use] @ basis @ rotation

        def error(p):
            pred = lattice @ Rotation.from_rotvec(p[:3]).as_matrix()
            xy = pred[:, :2] * (p[5] if free_scale else 1.0) + p[3:5] - points[use]
            depth = cone_distance(pred) / 1.3 if cone else 0.2 * pred[:, 2]
            if not free_scale:
                return np.r_[xy.ravel(), depth]
            return np.r_[xy.ravel(), depth, (p[5] - 1) / 0.006]

        n = 6 if free_scale else 5
        result = least_squares(
            error,
            np.r_[np.zeros(3), center, scale][:n],
            bounds=(
                ([-0.04] * 3 + [-3, -3, 0.99])[:n],
                ([0.04] * 3 + [3, 3, 1.01])[:n],
            ),
            loss="soft_l1",
        )
        rotation = rotation @ Rotation.from_rotvec(result.x[:3]).as_matrix()
        center = result.x[3:5]
        scale = result.x[5] if free_scale else 1.0
    _, keys, valid = assess(rotation[None], (points - center) / scale)
    hkl = keys[0].astype(int)
    pred = hkl @ basis @ rotation
    residual = np.linalg.norm(pred[:, :2] * scale + center - points, axis=1)
    good = valid[0] & (residual < 1.6) & np.any(hkl != 0, axis=1)
    # Two nearby maxima cannot both represent the same index.
    seen = set()
    for i in np.argsort(residual, kind="stable"):
        if good[i]:
            key = tuple(hkl[i])
            good[i] = key not in seen
            seen.add(key)
    if good.sum() < 8:
        return None
    # Measure distance to the precession cone in reciprocal-space pixels.
    excess = cone_distance(pred)
    score = np.exp(-0.5 * (residual**2 + (excess / 1.3) ** 2))[good].sum()
    return score, (hkl, good, residual, rotation), center, scale


def search(item, *, correction=None):
    name, points, _ = item
    if len(points) < 8:
        return [], []
    if correction is not None:
        points = points @ correction
        item = name, points, item[2]
    fits = [
        fit
        for r in seeds(points)
        if (fit := refine_joint(r, points, free_scale=correction is None)) is not None
    ]
    fits.sort(key=lambda f: -f[0])
    records = []
    for rank, (score, (hkl, good, residual, rotation), center, scale) in enumerate(
        fits, 1
    ):
        records.append(
            dict(
                file=name,
                rank=rank,
                score=score,
                spots=int(good.sum()),
                rms=float(np.sqrt(np.mean(residual[good] ** 2))),
                dx=center[0],
                dy=center[1],
                calibration=calibration / scale,
                **{f"r{i}{j}": rotation[i, j] for i, j in np.ndindex(3, 3)},
            )
        )
    if not fits:
        return [], []
    _, fit, _, scale = fits[0]
    return assignments(item, fit, scale), records


def index_multi(item):
    return search(item)[0]


def real_tasks(source, archive_path="data/raw.zip"):
    import pandas as pd
    import zipfile
    from pathlib import Path

    frames = pd.read_csv(source / "frames.csv").set_index("file", verify_integrity=True)
    with zipfile.ZipFile(archive_path) as archive:
        names = sorted(
            Path(f).name
            for f in archive.namelist()
            if f.lower().endswith((".tiff", ".tif"))
        )
    peaks = pd.read_csv(source / "peaks.csv")
    if names != sorted(frames.index) or not peaks.file.isin(frames.index).all():
        raise ValueError("Archive contents do not match the inventory")
    groups = {name: g for name, g in peaks.groupby("file")}

    def task(name):
        frame = frames.loc[name]
        if frame.peaks == 0 and name not in groups:
            return name, np.empty((0, 2)), np.empty(0)
        g = groups[name]
        xy = g[["x", "y"]].values - frame[["center_x", "center_y"]].values
        if not np.isfinite(xy).all() or len(g) != frame.peaks:
            raise ValueError(name)
        return name, xy, g.counts.values

    return frames, list(map(task, names))


def run_real(pool, source, out, *, correction=None, archive_path="data/raw.zip"):
    from functools import partial
    import pandas as pd

    frames, tasks = real_tasks(source, archive_path)
    rows, records = [], []
    for found, options in pool.map(partial(search, correction=correction), tasks):
        rows.extend(found)
        records.extend(options)
    df = pd.DataFrame(
        rows, columns=["file", "h", "k", "l", "counts", "error_px", "rms_A", "rms_B"]
    )
    df.to_csv(out / "candidates.csv", index=False)
    options = pd.DataFrame(records)
    options.to_csv(out / "orientations.csv", index=False)
    frames["solutions"] = (
        options.groupby("file").size().reindex(frames.index, fill_value=0)
    )
    frames["indexed"] = df.groupby("file").size().reindex(frames.index, fill_value=0)
    frames.to_csv(out / "frames.csv")
    print(len(frames), df.file.nunique(), len(df), df.error_px.median(), flush=True)
