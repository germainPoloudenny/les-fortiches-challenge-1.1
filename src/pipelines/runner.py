"""Run a team pipeline configuration in an isolated directory."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib
import zipfile

import numpy as np
from src.benchmark.metrics import measure, digest
from src.diffraction.pipeline import simulate, structural, export
from src.diffraction.axes.disambiguation import alternatives, HKL

STAGES = ("detection", "indexing", "integration", "axes", "merging")


# Resolve short stage names independently of the package layout.
BUILTINS = {
    "pipeline": "src.diffraction.pipeline",
    "partiality_control": "src.diffraction.validation.partiality_control",
}


def stage_module(name: str):
    if name.startswith("diffraction."):
        name = "src." + name
    return import_module(BUILTINS.get(name, name))


def configuration(name: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid pipeline name")
    path = Path("src/pipelines") / (name + ".toml")
    params = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(params) != {*STAGES, "structure"} or type(params["structure"]) is not bool:
        raise ValueError("Incomplete or unknown configuration")
    funcs = {}
    for key in STAGES:
        module, attr = params[key].split(":")
        funcs[key] = getattr(stage_module(module), attr)
        if not callable(funcs[key]):
            raise TypeError(params[key])
    return params, funcs


def metadata(name, params, workers):
    git = None
    if shutil.which("git"):
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
        if res.returncode == 0:
            git = res.stdout.strip()
    files = {
        p
        for pattern in (
            "run.py",
            "src/**/*.py",
            f"src/pipelines/{name}.toml",
            "requirements.txt",
        )
        for p in Path(".").glob(pattern)
    }
    for stage in STAGES:
        files.add(
            Path(stage_module(params[stage].split(":")[0]).__file__)
            .resolve()
            .relative_to(Path.cwd())
        )
    hashes = {str(p): digest(p) for p in sorted(files)}
    return dict(
        pipeline=name,
        params=params,
        workers=workers,
        command=sys.argv,
        git=git,
        sources=hashes,
        code_sha256=hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        python=sys.version,
        versions={
            p: version(p)
            for p in ("numpy", "pandas", "scipy", "tifffile", "networkx", "gemmi")
        },
        protocol="cc-half-fixed-v1",
        evaluator=hashes[str(Path("src/benchmark/metrics.py"))],
    )


def solve_candidate(out: Path, info: dict, workers: int) -> dict:
    from src.diffraction.structure.screen import search
    from src.diffraction.structure.screen_score import main as score

    search_dir, fits = out / "search", out / "fits"
    # Only the frozen intensity file and minimal run identity enter the solver.
    source = {k: info[k] for k in ("pipeline", "hkl_sha256", "reflections", "id")}
    threads = min(4, workers)
    slots = min(workers // threads, 6)
    search([out], search_dir, 0, slots, threads, metadata={out: source})
    chosen = score(search_dir, fits, slots)
    if len(chosen) != 1 or chosen[0]["fold"] != "full":
        raise ValueError(
            "Expected one full-data aspirin candidate. Check fits/scores.csv"
        )
    row = chosen[0]
    candidate = out / "candidate.cif"
    shutil.copyfile(fits / (info["pipeline"] + "_candidate.cif"), candidate)
    return dict(
        candidate_sha256=digest(candidate),
        solver_option=row["option"],
        solver_group=row["group"],
        candidate_r1=float(row["r1"]),
        candidate_n=int(row["n"]),
    )


def execute(
    name: str, workers: int, *, solve: bool = False, reference: Path | None = None,
    archive_path: Path | None = None,
    output_root: Path = Path("results/runs"),
) -> Path:
    start = time.monotonic()
    if workers < 1:
        raise ValueError("Invalid worker count")
    params, steps = configuration(name)
    demo = name == "demo"
    if demo and archive_path is not None:
        raise ValueError("Demo generates its own images")
    if demo and params["structure"]:
        raise ValueError("The demo cannot use SHELX")
    if reference is not None and not solve:
        raise ValueError("--reference requires --solve")
    if solve and demo:
        raise ValueError("--solve requires experimental data")
    if params["structure"] or solve:
        for binary in ("shelxt", "shelxl"):
            if not shutil.which(binary):
                raise FileNotFoundError(
                    f"{binary} is required. Use --pipeline variant without --solve to run without SHELX."
                )
    out = (
        output_root
        / name
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    archive = out / "simulation.zip" if demo else (archive_path or Path("data/raw.zip"))
    if demo:
        simulate(archive)
    with zipfile.ZipFile(archive) as z:
        names = [
            Path(k).name for k in z.namelist() if k.lower().endswith((".tif", ".tiff"))
        ]
    if len(set(names)) != len(names) or len(names) != (24 if demo else 664):
        raise ValueError("Unexpected TIFF file count or duplicate file names")
    info = metadata(name, params, workers)
    info.update(
        id=out.name, input_sha256=digest(archive), images=len(names), synthetic=demo
    )
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Peak detection", flush=True)
    steps["detection"](archive, out, workers)
    print("Indexing", flush=True)
    options, raw = steps["indexing"](archive, out, workers)
    alternatives(raw)
    if (
        not set(raw.file) <= set(names)
        or options.file.duplicated().any()
        or set(options.file) != set(raw.file)
    ):
        raise ValueError("Inconsistent frame selection")
    options.to_csv(out / "orientations.csv", index=False)
    raw.to_csv(out / "indices.csv", index=False)
    print("Integration", flush=True)
    pred = steps["integration"](archive, out, options, raw)
    if (
        set(pred.file) != set(raw.file)
        or pred.duplicated(["file", *HKL]).any()
        or not np.isfinite(pred[[*HKL, "counts", "sigma"]]).all().all()
        or (pred.sigma <= 0).any()
    ):
        raise ValueError("Invalid measurements")
    pred.to_csv(out / "measurements.csv", index=False)
    swap = steps["axes"](raw, pred)
    if (
        not swap.index.is_unique
        or set(swap.index) != set(raw.file)
        or swap.dtype != bool
    ):
        raise ValueError("Incompatible axis assignments")
    merge = steps["merging"]
    print("Merging", flush=True)
    if params["structure"]:
        table, swap, extra = structural(out, raw, pred, swap, merge)
        info.update(extra)
    else:
        table = merge(raw, pred, swap)
        export(table, out, demo)
    swap.rename("swap").to_csv(out / "choices.csv")
    info.update(
        frames=len(swap),
        spots=len(raw),
        measurements=len(pred),
        reflections=len(table),
        hkl_sha256=digest(out / "monoclinic.hkl"),
        selection_sha256=hashlib.sha256(
            "\n".join(sorted(swap.index)).encode()
        ).hexdigest(),
    )
    info.update(measure(raw, pred, swap, merge, out))
    if solve:
        print("Structure search", flush=True)
        info.update(solve_candidate(out, info, workers))
        if reference is not None:
            from src.benchmark.structure import assess

            info.update(assess(out / "candidate.cif", reference))
            print({k: info[k] for k in ("rmsd_A", "element_matches", "solver_group")})
    info["seconds"] = round(time.monotonic() - start, 2)
    temp = out / "metrics.tmp"
    temp.write_text(
        json.dumps(info, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.rename(out / "metrics.json")
    print({k: info[k] for k in ("frames", "reflections", "cc_half", "seconds")})
    return out


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--pipeline")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--solve", action="store_true", help="Screen and refine aspirin candidates"
    )
    parser.add_argument(
        "--reference", type=Path, help="Evaluate a selected candidate against this CIF"
    )
    args = parser.parse_args()
    execute(
        "demo" if args.demo else args.pipeline,
        args.workers,
        solve=args.solve,
        reference=args.reference,
    )
