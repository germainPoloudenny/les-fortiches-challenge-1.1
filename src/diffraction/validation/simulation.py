"""Explore the geometry of challenge 1.1 using Python, NumPy and SciPy.
Run python3 -m src.diffraction.validation.simulation. No intensities are simulated.
"""

import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from concurrent.futures import ProcessPoolExecutor

seed = 20261215
a, b, c = 11.429, 6.597, 11.395
beta = np.deg2rad(95.750)
direct = np.array([[a, 0, 0], [0, b, 0], [c * np.cos(beta), 0, c * np.sin(beta)]])
reciprocal = np.linalg.inv(direct).T
indices = np.mgrid[-10:11, -6:7, -10:11].reshape(3, -1).T
vectors = indices @ reciprocal
radius = np.linalg.norm(vectors, axis=1)
# Swap axes and reverse b to preserve a proper rotation.
alternative = (indices[:, [2, 1, 0]] * [1, -1, 1]) @ reciprocal
u, _, vt = np.linalg.svd(alternative.T @ vectors)
alternative = alternative @ (u @ vt)
assert np.linalg.det(u @ vt) > 0
calibration = 0.00583000  # Å^-1/px, datainfo.txt
precession = np.deg2rad(1.0)
wavelength = 0.02508  # Å, assuming 200 kV
noise_levels = [0.25, 0.5, 1.0]
repeats = 100


def zone(uvw):
    beam = np.array(uvw) @ direct
    beam /= np.linalg.norm(beam)
    x = np.cross(beam, [0, 0, 1])
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(beam, x), beam))


def residual(params, points, observed):
    rotation = Rotation.from_rotvec(params[:3]).as_matrix()
    prediction = (points @ rotation)[:, :2] * params[3]
    return (prediction - observed).ravel()


def fit(points, observed):
    # Subtract the mean to remove the center offset before local fitting.
    return least_squares(
        residual,
        [0, 0, 0, 1],
        args=(points, observed),
        bounds=([-0.01] * 3 + [0.99], [0.01] * 3 + [1.01]),
    ).fun


def simulate(task):
    index, orientation, model = task
    rng = np.random.default_rng([seed, index])
    q = vectors @ orientation
    valid = (radius >= 0.1) & (radius <= 0.8)
    if model == "precession":
        # A beam direction on the cone reaches the Ewald sphere within tolerance.
        transverse = np.linalg.norm(q[:, :2], axis=1)
        offset = q[:, 2] * np.cos(precession) + wavelength * radius**2 / 2
        mask = valid & (abs(offset) <= transverse * np.sin(precession) + 0.001)
    else:
        mask = valid & (abs(q[:, 2]) <= 0.008)
    if mask.sum() < 8 or np.linalg.matrix_rank(q[mask, :2]) < 2:
        return None
    scale = 500 if model == "initial" else 1 / calibration
    true = q[mask] * scale
    other = (alternative[mask] @ orientation) * scale
    true -= true.mean(axis=0)
    other -= other.mean(axis=0)
    observed = true[:, :2]
    delta = fit(other, observed)
    row = dict(
        frame=index,
        model=model,
        spots=len(true),
        rms_px=np.linalg.norm(delta) / np.sqrt(len(true)),
    )
    if index < 40 or index in {100, 101, 110}:
        for sigma in noise_levels:
            wins = 0
            for noise in rng.normal(0, sigma, (repeats, *observed.shape)):
                measured = observed + noise - noise.mean(axis=0)
                correct = np.linalg.norm(fit(true, measured))
                swapped = np.linalg.norm(fit(other, measured))
                wins += (
                    0.5 if abs(correct - swapped) < 1e-7 else float(correct < swapped)
                )
            row[f"fraction_correct_{sigma}px"] = wins / repeats
    return row


if __name__ == "__main__":
    rng = np.random.default_rng(seed)
    # Reproduce the original orientations after the first five zone axes.
    for count in (260, 114, 102, 146, 126):
        rng.normal(size=(300, count, 2))
    matrices = Rotation.random(500, random_state=rng).as_matrix()
    models = ["initial", "calibration", "precession"]
    tasks = [
        (i, rotation, model) for i, rotation in enumerate(matrices) for model in models
    ]
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows = [r for r in pool.map(simulate, tasks) if r is not None]
    with Path("simulation.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for model in models:
        group = [r for r in rows if r["model"] == model]
        print(
            model,
            len(group),
            np.median([r["spots"] for r in group]),
            np.percentile([r["rms_px"] for r in group], [10, 50, 90]),
        )
        for key in list(rows[0])[4:]:
            scores = [r[key] for r in group if key in r]
            print(key, len(scores), np.mean(scores))
