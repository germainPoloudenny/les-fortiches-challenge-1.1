"""Run an exploratory shelxt monoclinic -l2 -t8 trial without reference atomic positions."""

from pathlib import Path
import numpy as np
import pandas as pd
from src.diffraction.validation.simulation import reciprocal


def swap_axes(hkl):
    return hkl[:, [2, 1, 0]] * [1, -1, 1]


def canonical(hkl):
    hkl = hkl.copy()
    # Group reflections related by the monoclinic cell metric.
    flip = (hkl[:, 0] < 0) | ((hkl[:, 0] == 0) & (hkl[:, 2] < 0))
    hkl[flip] *= [-1, 1, -1]
    hkl[:, 1] = abs(hkl[:, 1])
    return hkl


def observations(df, swap, *, min_spots: int = 12):
    df = df.copy()
    hkl = df[["h", "k", "l"]].to_numpy().copy()
    hkl[swap] = swap_axes(hkl[swap])
    hkl = canonical(hkl)
    df[["h", "k", "l"]] = hkl
    df["q"] = np.linalg.norm(hkl @ reciprocal, axis=1)
    df = df[
        (df.q < 1.15) & (df.groupby("file").file.transform("size") >= min_spots)
    ].copy()
    df["I"] = df.counts / df.groupby("file").counts.transform("median") * 100
    return df


def frame_means(obs):
    return obs.groupby(["h", "k", "l", "file"]).I.mean()


def half_summary(obs):
    table = frame_means(obs).groupby(level=["h", "k", "l"]).agg(["mean", "median"])
    table["q"] = np.linalg.norm(
        table.index.to_frame(index=False).values @ reciprocal, axis=1
    )
    return table


def merge(df, swap, output, *, min_spots: int = 12):
    df = observations(df, swap, min_spots=min_spots)
    unique = df.groupby(["h", "k", "l"]).I.agg(["median", "size"])
    with (output / "monoclinic.hkl").open("w") as f:
        for (h, k, ell), (value, n) in unique.iterrows():
            f.write(f"{h:4d}{k:4d}{ell:4d}{value:8.2f}{value/np.sqrt(n):8.2f}\n")
        f.write("   0   0   0    0.00    0.00\n")
    (output / "monoclinic.ins").write_text("""TITL Aspirin exploratory P1
CELL 0.02508 11.429 6.597 11.395 90 95.750 90
LATT -1
SFAC C O H
UNIT 36 16 32
HKLF 4
END
""")
    return dict(
        frames=df.file.nunique(),
        observations=len(df),
        unique=len(unique),
        repeated=int((unique["size"] > 1).sum()),
    )


if __name__ == "__main__":
    df = pd.read_csv("candidates.csv")
    print(merge(df, df.rms_B < df.rms_A, Path(".")))
