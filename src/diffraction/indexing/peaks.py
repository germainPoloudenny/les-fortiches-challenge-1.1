"""Explore peak extraction from the NanoMEGAS raw.zip archive."""

import csv
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


def detect(data):
    image = tifffile.imread(io.BytesIO(data)).astype(float)
    smooth = gaussian_filter(image, 1)
    excess = smooth - gaussian_filter(image, 5)
    y, x = np.where((smooth == maximum_filter(smooth, 9)) & (excess > 7))
    points = []
    dy, dx = np.mgrid[-5:6, -5:6]
    for i, j in zip(x, y):
        if min(i, j) < 5 or max(i, j) >= 507:
            continue
        patch = image[j - 5 : j + 6, i - 5 : i + 6]
        r2 = dx**2 + dy**2
        background = np.median(patch[r2 >= 20])
        signal = (patch - background) * (r2 <= 16)
        total = signal.sum()
        if total < 8 * np.sqrt(max(1, background) * 49) or total < 80:
            continue
        offset = np.array([(signal * dx).sum(), (signal * dy).sum()]) / total
        if np.linalg.norm(offset) > 2:
            continue
        points.append([i + offset[0], j + offset[1], total])
    points = np.array(sorted(points, key=lambda p: -p[2])).reshape(-1, 3)
    return points


def refine_center(peaks, center):
    if len(peaks):
        tree = cKDTree(peaks[:, :2])
        for tolerance in (4, 2):
            distance, partner = tree.query(2 * center - peaks[:, :2])
            ok = (distance < tolerance) & (np.arange(len(peaks)) < partner)
            if ok.sum() >= 3:
                center = np.median((peaks[ok, :2] + peaks[partner[ok], :2]) / 2, axis=0)
        return center, ok.sum()
    return center, 0


def extract(item):
    name, data = item
    points = detect(data)
    if not len(points):
        return name, None, points, 0
    center = points[0, :2].copy()
    peaks = points[1:]
    peaks = peaks[np.linalg.norm(peaks[:, :2] - center, axis=1) > 12]
    center, pairs = refine_center(peaks, center)
    return name, center, peaks, pairs


def frames(archive):
    for name in sorted(archive.namelist()):
        if name.lower().endswith((".tiff", ".tif")):
            yield Path(name).name, archive.read(name)


def save(archive_path, output, workers=8):
    with zipfile.ZipFile(archive_path) as archive, ThreadPoolExecutor(
        workers
    ) as pool, open(output / "frames.csv", "w") as f, open(
        output / "peaks.csv", "w"
    ) as p:
        info, spots = csv.writer(f), csv.writer(p)
        info.writerow(["file", "center_x", "center_y", "peaks", "pairs"])
        spots.writerow(["file", "x", "y", "counts"])
        for name, center, points, pairs in pool.map(extract, frames(archive)):
            xy = center if center is not None else ["", ""]
            info.writerow([name, *xy, len(points), pairs])
            spots.writerows([name, *point] for point in points)


if __name__ == "__main__":
    save(sys.argv[1], Path("."))
