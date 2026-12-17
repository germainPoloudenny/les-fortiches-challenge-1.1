"""Provide interchangeable stages for the experimental pipeline and the demo."""

import io
import re
import shutil
import subprocess
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import tifffile

from src.diffraction.indexing import peaks
from src.diffraction.intensities import integration
from src.diffraction.axes.absences import decision, measurements
from src.diffraction.axes.model_axes import choose, vote
from src.diffraction.validation.positive_control import KEYS, crystal, generate, intensities
from src.diffraction.structure.scattering import run, sfac
from src.diffraction.axes.disambiguation import HKL, axis_inputs, choose_axes
from src.diffraction.axes.em_indexing import fit, sources
from src.diffraction.indexing.multi_index import run_real
from src.diffraction.indexing.precession import real_refit, select
from src.diffraction.validation.thresholds import run_shelxt
from src.diffraction.structure.symmetry import distances, molecule, origins, read, refine, refined

INS = """TITL Aspirin exploratory P1
CELL 0.02508 11.429 6.597 11.395 90 95.750 90
LATT -1
SFAC C O H
UNIT 36 16 32
HKLF 4
END
"""
MergeFunction = Callable[[pd.DataFrame, pd.DataFrame, pd.Series], pd.DataFrame]


def simulate(path: Path) -> None:
    values = intensities(crystal(), KEYS)
    values *= 200000 / values.max()
    with zipfile.ZipFile(path, "x") as archive:
        for i in range(24):
            image, *_ = generate(i, "clean", values)
            stream = io.BytesIO()
            tifffile.imwrite(stream, image)
            item = zipfile.ZipInfo(f"raw/sim_{i:04d}.tiff")
            archive.writestr(
                item, stream.getvalue(), compress_type=zipfile.ZIP_DEFLATED
            )


def detect(archive: Path, out: Path, workers: int) -> None:
    peaks.save(archive, out, workers)


def index(archive: Path, out: Path, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = out / "multi"
    base.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        run_real(pool, out, base, archive_path=archive)
        df = pd.read_csv(base / "candidates.csv")
        eligible = df[df.groupby("file").file.transform("size") >= 12]
        options, rows = real_refit(
            pool, eligible, initial=out, base=base, archive_path=archive
        )
    selected = select(options, rows)
    ids = selected.index[selected.geometric]
    return options[options.option.isin(ids)], rows[rows.option.isin(ids)]


def integrate(
    archive: Path, out: Path, options: pd.DataFrame, raw: pd.DataFrame
) -> pd.DataFrame:
    return integration.extract(raw, options=options, initial=out, archive_path=archive)


def axes(raw: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    files, prior, src = sources(raw, pred)
    data = src["integration"]
    _, em, _ = fit(data, files, prior)
    signs, _, _ = decision(measurements(pred), files, prior, data, em, True)
    return pd.Series(signs < 0, index=files)


def collective(raw: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    rms, prior, data = axis_inputs(raw)
    signs, _ = choose_axes(rms, prior, data)
    return pd.Series(signs < 0, index=rms.index)


def export(table: pd.DataFrame, out: Path, demo: bool = False) -> None:
    from src.diffraction.validation.positive_control import INS as synthetic

    if (
        table.empty
        or table.index.names != HKL
        or not table.index.is_unique
        or not np.isfinite(table[["mean", "sigma", "size"]]).all().all()
        or (table.sigma <= 0).any()
        or (table["size"] <= 0).any()
    ):
        raise ValueError("Invalid merge")
    integration.write_hkl(table, out, instructions=synthetic if demo else INS)


def solve(folder: Path) -> Path:
    if run_shelxt(folder) == "no_group":
        raise RuntimeError(f"SHELXT found no usable space group in {folder}")
    res = folder / "monoclinic_a.res"
    if "a'=c, b'=-b, c'=a" not in res.read_text() or "in Pc" not in res.read_text():
        raise ValueError(f"Solution in {res} is incompatible with reconstruction")
    return res


def structural(
    out: Path, raw: pd.DataFrame, pred: pd.DataFrame, swap: pd.Series, merge: MergeFunction
):
    initial = out / "before"
    initial.mkdir()
    export(merge(raw, pred, swap), initial)
    res = solve(initial)
    shutil.copyfile(res, initial / "test.ins")
    shutil.copyfile(res.with_suffix(".hkl"), initial / "test.hkl")
    with (initial / "test.log").open("x") as log:
        subprocess.run(
            ["shelxl", "test", "-t2"],
            cwd=initial,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    c, r, t, x, labels = read(initial / "test.res")
    fragment = molecule(x, r, t, c, labels)
    if fragment is None:
        raise ValueError("Could not identify the molecular fragment")
    _, xyz, el = fragment
    center = max(origins(x, r, t, c), key=lambda d: d["score"])
    seed = initial / "cycle"
    refine(seed, res, c, r, center["translation"], xyz - center["u"] / 2, el, True)
    cards = "\n".join(sfac(e, 0.6)[0] for e in "CO")
    before = run(seed, initial / "electrons", cards, False)
    score = vote(pred, (c, *refined(before))).reindex(swap.index)
    alt = pd.Series(choose(np.where(swap, -1, 1), score.values) < 0, index=swap.index)
    pd.DataFrame(dict(initial=swap, score=score, final=alt)).to_csv(out / "votes.csv")
    table = merge(raw, pred, alt)
    export(table, out)
    final = solve(out)
    shutil.copyfile(seed / "model.ins", out / "model.ins")
    shutil.copyfile(final.with_suffix(".hkl"), out / "model.hkl")
    after = run(out, out / "electrons", cards, False)
    log = (after / "model.log").read_text()
    match = re.search(r"and\s+([0-9.]+) for all\s+(\d+) data", log)
    if not match:
        raise ValueError("Incomplete refinement")
    sites, _, _ = refined(after)
    return (
        table,
        alt,
        dict(
            r1=float(match[1]),
            r1_n=int(match[2]),
            changed=int((swap != alt).sum()),
            co_A=float(distances(sites, sites, c)[10, 11]),
        ),
    )
