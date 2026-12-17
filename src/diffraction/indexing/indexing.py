"""Search orientations, match two vectors and refine locally without imposing symmetry."""

import itertools
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from src.diffraction.validation.simulation import reciprocal, calibration, vectors, radius

basis = reciprocal / calibration
inverse = np.linalg.inv(basis)
grid = vectors / calibration
length = radius / calibration


def candidates(points):
    sizes = np.linalg.norm(points, axis=1)
    selected = []
    for i, size in enumerate(sizes):
        if 16 < size < 105 and all(
            np.linalg.norm(points[i] + points[j]) > 4 for j in selected
        ):
            selected.append(i)
        if len(selected) == 6:
            break
    for i, j in itertools.combinations(selected, 2):
        p, q = points[[i, j]]
        x = p / sizes[i]
        y = np.array([-x[1], x[0]])
        if abs(q @ y) < 0.35 * sizes[j]:
            continue
        first = grid[np.abs(length - sizes[i]) < 1.6]
        second = grid[np.abs(length - sizes[j]) < 1.6]
        if not len(first) or not len(second):
            continue
        axes = first / np.linalg.norm(first, axis=1)[:, None]
        along = axes @ second.T
        across = np.sqrt(np.maximum(0, (second**2).sum(axis=1) - along**2))
        m, n = np.where((along - q @ x) ** 2 + (across - abs(q @ y)) ** 2 < 2.1**2)
        if not len(m):
            continue
        u = axes[m]
        v = (second[n] - u * along[m, n, None]) * np.sign(q @ y) / across[m, n, None]
        yield np.stack(
            [u * x[0] + v * y[0], u * x[1] + v * y[1], np.cross(u, v)], axis=2
        )


def assess(rotations, points):
    projected = np.column_stack((points, np.zeros(len(points))))
    hkl = np.rint(projected @ (rotations.transpose(0, 2, 1) @ inverse))
    pred = hkl @ (basis @ rotations)
    distance = np.sum((pred[:, :, :2] - points) ** 2, axis=2)
    depth = np.abs(pred[:, :, 2])
    score = np.sum(np.exp(-distance / 4 - (depth / 3) ** 2), axis=1)
    return score, hkl, (distance < 2.5**2) & (depth < 5)


def refine(rotation, points):
    center = np.zeros(2)
    for _ in range(3):
        _, hkl, valid = assess(rotation[None], points - center)
        use = valid[0]
        if use.sum() < 6:
            return None
        lattice = hkl[0, use] @ basis

        def error(params):
            prediction = (
                lattice @ rotation @ Rotation.from_rotvec(params[:3]).as_matrix()
            )
            return np.column_stack(
                (prediction[:, :2] + params[3:] - points[use], 0.2 * prediction[:, 2])
            ).ravel()

        result = least_squares(
            error,
            np.zeros(5),
            bounds=([-0.04] * 3 + [-3] * 2, [0.04] * 3 + [3] * 2),
            loss="soft_l1",
        )
        rotation = rotation @ Rotation.from_rotvec(result.x[:3]).as_matrix()
        center = result.x[3:]
    _, hkl, valid = assess(rotation[None], points - center)
    pred = hkl[0] @ basis @ rotation
    residual = np.linalg.norm(pred[:, :2] + center - points, axis=1)
    good = valid[0] & (residual < 1.6)
    return hkl[0].astype(int), good, residual, rotation


def index(item):
    name, points, counts = item
    best = 0
    rotation = None
    for batch in candidates(points):
        for start in range(0, len(batch), 1024):
            chunk = batch[start : start + 1024]
            scores, _, _ = assess(chunk, points[:40])
            if scores.max() > best:
                rotation = chunk[scores.argmax()]
                best = scores.max()
    if rotation is None:
        return []
    fit = refine(rotation, points)
    if fit is None:
        return []
    return assignments(item, fit)


def assignments(item, fit, scale=1.0):
    name, points, counts = item
    hkl, good, residual, rotation = fit
    lattice_basis = basis * scale
    swapped = hkl[:, [2, 1, 0]] * [1, -1, 1]
    u, _, vt = np.linalg.svd(
        (swapped[good] @ lattice_basis).T @ (hkl[good] @ lattice_basis @ rotation)
    )

    def rms(lattice, initial):
        def error(params):
            pred = lattice @ initial @ Rotation.from_rotvec(params).as_matrix()
            diff = pred[:, :2] - points[good]
            return (diff - diff.mean(axis=0)).ravel()

        return np.linalg.norm(
            least_squares(error, np.zeros(3), bounds=(-0.025, 0.025)).fun
        ) / np.sqrt(good.sum())

    if good.sum() < 8:
        return []
    r1 = rms(hkl[good] @ lattice_basis, rotation)
    r2 = rms(swapped[good] @ lattice_basis, u @ vt)
    return [
        [name, *hkl[i], counts[i], residual[i], r1, r2] for i in np.flatnonzero(good)
    ]


if __name__ == "__main__":
    frames = pd.read_csv("frames.csv").set_index("file")
    tasks = []
    for name, group in pd.read_csv("peaks.csv").groupby("file"):
        frame = frames.loc[name]
        if frame.pairs < 3:
            continue
        points = group[["x", "y"]].values - frame[["center_x", "center_y"]].values
        tasks.append((name, points, group.counts.values))
    with ProcessPoolExecutor(12) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(index, tasks)))
    df = pd.DataFrame(
        rows, columns=["file", "h", "k", "l", "counts", "error_px", "rms_A", "rms_B"]
    )
    df.to_csv("candidates.csv", index=False)
    print(len(tasks), len(df), df.file.nunique(), df.error_px.median())
    print(df.groupby("file").size().describe())
