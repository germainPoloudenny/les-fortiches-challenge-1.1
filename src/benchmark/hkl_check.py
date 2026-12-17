"""Run independent SHELXT trials on the challenge HKL export, without a model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import math
from pathlib import Path
import subprocess

# The delivered HKL does not encode the unit cell or the radiation wavelength.
INS = """TITL Aspirin diffraction
CELL 0.02508 11.429 6.597 11.395 90 95.750 90
LATT -1
SFAC C O H
UNIT 36 16 32
HKLF 4
END
"""
OPTIONS = {"standard": (), "wide": ("-a0.8",), "chem": ("-a0.8", "-y")}


def check(payload):
    rows = payload.decode("ascii").splitlines()
    if not rows or len(rows) < 2:
        raise ValueError("No intensity data")
    seen = set()
    for i, line in enumerate(rows):
        if len(line) != 28:
            raise ValueError(f"Expected 3I4,2F8.2 at line {i+1}")
        key = tuple(int(line[k : k + 4]) for k in (0, 4, 8))
        intensity, sigma = float(line[12:20]), float(line[20:28])
        if i == len(rows) - 1:
            if any(key) or intensity or sigma:
                raise ValueError("Missing terminator")
        elif (
            not any(key)
            or key in seen
            or not math.isfinite(intensity)
            or not math.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError(f"Invalid reflection at line {i+1}")
        seen.add(key)
    return len(rows) - 1


def trial(folder, payload, option, threads, *, timeout=None):
    folder.mkdir(parents=True)
    (folder / "input.hkl").write_bytes(payload)
    (folder / "input.ins").write_text(INS, encoding="ascii")
    cmd = ["shelxt", "input", "-l2", f"-t{threads}", *OPTIONS[option]]
    with (folder / "input.log").open("x") as stream:
        subprocess.run(
            cmd,
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
        )
    log = (folder / "input.log").read_text()
    if "SHELXT finished" not in log:
        raise RuntimeError(folder)
    if (folder / "input.hkl").read_bytes() != payload:
        raise ValueError("Solver changed its input")
    results = sorted(folder.glob("input_*.res"))
    print(folder, len(results), flush=True)
    return dict(
        trial=folder.name,
        option=option,
        command=" ".join(cmd),
        sha256=sha256(payload).hexdigest(),
        solutions=len(results),
        first=results[0].read_text().splitlines()[0] if results else "",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hkl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.repeat, args.workers, args.threads) < 1:
        parser.error("Use positive counts")
    payload = args.hkl.read_bytes()
    print(check(payload), "unique reflections")
    args.output.mkdir(parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(
                trial, args.output / f"{option}-{i}", payload, option, args.threads
            )
            for i in range(args.repeat)
            for option in OPTIONS
        ]
        rows = [job.result() for job in jobs]
    with (args.output / "trials.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
