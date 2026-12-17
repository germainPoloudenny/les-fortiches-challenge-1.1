"""Check index assignments for peaks of known origin."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from src.diffraction.validation import simulation as sim
from src.diffraction.structure.reflections import swap_axes


def patterns(n=100, seed=sim.seed + 1):
    rng = np.random.default_rng(seed)
    for i in range(n):
        while True:
            q = sim.vectors @ Rotation.random(random_state=rng).as_matrix()
            depth = (
                q[:, 2] * np.cos(sim.precession) + sim.wavelength * sim.radius**2 / 2
            )
            mask = (
                (sim.radius > 0.1)
                & (sim.radius < 0.92)
                & (
                    abs(depth)
                    <= np.linalg.norm(q[:, :2], axis=1) * np.sin(sim.precession) + 0.001
                )
            )
            ids = rng.permutation(np.flatnonzero(mask))[:36]
            if len(ids) >= 16:
                break
        for model in ("clean", "noisy", "null"):
            sigma = 0.25 if model == "clean" else 0.85
            factor = rng.uniform(0.992, 1.008)
            xy = q[ids, :2] * factor / sim.calibration
            hkl = sim.indices[ids]
            if model == "noisy":
                xy = np.vstack([xy, rng.uniform(-120, 120, (24, 2))])
                hkl = np.vstack([hkl, np.zeros((24, 3), int)])
            if model == "null":
                # Generate opposite pairs without a common lattice.
                angle = rng.uniform(0, 2 * np.pi, 25)
                p = rng.uniform(18, 150, (25, 1)) * np.column_stack(
                    [np.cos(angle), np.sin(angle)]
                )
                xy = np.vstack([p, -p])
                hkl = np.zeros((50, 3), int)
            xy += rng.normal(0, sigma, xy.shape) + rng.uniform(-0.7, 0.7, 2)
            order = rng.permutation(len(xy))
            name = f"{model}_{i:03d}"
            yield (name, xy[order], np.arange(len(xy), 0, -1)), hkl[order], factor


def measure(rows, truth):
    # Apply the same transformation to every spot in the frame.
    if not rows:
        return dict(assigned=0, correct=0, strict=0, success=False)
    found = np.array([r[1:4] for r in rows], int)
    target = truth[[len(truth) - int(r[4]) for r in rows]]
    valid = np.any(target != 0, axis=1)

    def matches(keys):
        return max(
            int((valid & np.all(keys * sign == target, axis=1)).sum())
            for sign in ([1, 1, 1], [-1, 1, -1], [1, -1, 1], [-1, -1, -1])
        )

    strict = matches(found)
    correct = max(strict, matches(swap_axes(found)))
    return dict(
        assigned=len(rows),
        correct=correct,
        strict=strict,
        success=correct >= 8 and correct >= 0.8 * len(rows),
    )


def benchmark(pool, method, seed=sim.seed + 1):
    cases = list(patterns(seed=seed))
    records = []
    for (item, truth, factor), rows in zip(
        cases, pool.map(method, [c[0] for c in cases]), strict=True
    ):
        records.append(
            dict(
                file=item[0],
                model=item[0].split("_")[0],
                scale=factor,
                **measure(rows, truth),
            )
        )
    return pd.DataFrame(records)
