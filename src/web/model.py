"""Read the same tables used for integration, preserving detector coordinates."""

import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from src.benchmark.hkl_check import check
from src.benchmark.metrics import digest


class Archive:
    def __init__(self, path: Path, expected: int = 664):
        self.path = path
        with zipfile.ZipFile(path) as z:
            files = [n for n in z.namelist() if n.lower().endswith((".tif", ".tiff"))]
        self.members = {Path(n).name: n for n in sorted(files)}
        if len(files) != expected or len(self.members) != expected:
            raise ValueError(
                f"Expected {expected} TIFF images with unique file names. Found {len(files)} images and {len(self.members)} unique names."
            )
        self.read(next(iter(self.members)))

    def read(self, name: str) -> np.ndarray:
        with zipfile.ZipFile(self.path) as z:
            with tifffile.TiffFile(io.BytesIO(z.read(self.members[name]))) as f:
                if len(f.pages) != 1 or f.pages[0].shape != (512, 512):
                    raise ValueError(
                        f"{name}: expected a single 512 × 512 detector image."
                    )
                return f.pages[0].asarray()


class Results:
    def __init__(self, path: Path, archive: Archive):
        self.path = path
        self.metrics = json.loads((path / "metrics.json").read_text())
        if self.metrics["input_sha256"] != digest(archive.path):
            raise ValueError("The ZIP changed during processing.")

        def read(name):
            return pd.read_csv(path / (name + ".csv"), float_precision="round_trip")

        self.frames = read("frames").set_index("file", verify_integrity=True)
        self.orient = read("orientations").set_index("file", verify_integrity=True)
        self.swap = read("choices").set_index("file", verify_integrity=True).swap
        if (
            set(self.frames.index) != set(archive.members)
            or set(self.swap.index) != set(self.orient.index)
            or len(self.swap) != self.metrics["frames"]
        ):
            raise ValueError("Frame inventory does not match the run.")
        self.spots = {
            k: g[["x", "y"]].to_numpy() for k, g in read("peaks").groupby("file")
        }
        m = read("measurements")
        self.labels = {}
        for name, g in m[m.matched].groupby("file"):
            indices = g[["h", "k", "l"]].to_numpy(int)
            self.labels[name] = list(zip(g.x, g.y, indices))
        self.hkl()

    def center(self, name: str) -> np.ndarray:
        xy = self.frames.loc[name, ["center_x", "center_y"]].to_numpy(float)
        if name in self.orient.index:
            xy += self.orient.loc[name, ["dx", "dy"]].to_numpy(float)
        return xy

    def hkl(self) -> bytes:
        file = self.path / "monoclinic.hkl"
        data = file.read_bytes()
        if (
            digest(file) != self.metrics["hkl_sha256"]
            or check(data) != self.metrics["reflections"]
        ):
            raise ValueError("HKL checksum or reflection count mismatch.")
        return data

    def describe(self):
        rms = (
            pd.read_csv(self.path / "indices.csv")
            .groupby("file")[["rms_A", "rms_B"]]
            .first()
        )
        frames = []
        for name, row in self.frames.iterrows():
            center = self.center(name)
            item = dict(
                file=name,
                points=self.spots.get(name, np.empty((0, 2))).round(2).tolist(),
                pairs=int(row.pairs),
                center=center.tolist() if np.isfinite(center).all() else None,
                labels=[],
            )
            if name in self.swap.index:
                swap = bool(self.swap[name])
                item.update(swap=swap, rms=rms.loc[name].tolist())
                for x, y, hkl in self.labels.get(name, []):
                    item["labels"].append([x, y, *hkl.tolist()])
            frames.append(item)
        result = dict(frames=frames, hkl=self.hkl().decode("ascii"))
        if self.metrics["pipeline"] == "cone":
            from src.web.planes import compare

            result["planes"] = compare(self.path, self.swap)
        return result
