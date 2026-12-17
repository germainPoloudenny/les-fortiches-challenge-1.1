"""Test simulated peaks, reindex experimental frames and merge intensities."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json

import pandas as pd
from src.diffraction.validation.indexing_control import benchmark
from src.diffraction.indexing.indexing import index
from src.diffraction.indexing.multi_index import index_multi, run_real
from src.diffraction.validation.simulation import seed
from src.diffraction.validation.thresholds import experiment


def simulations(pool, out, number):
    for name, method in [("initial", index), ("multi", index_multi)]:
        data = benchmark(pool, method, seed + number)
        suffix = "" if number == 1 else "_validation"
        data.to_csv(out / f"{name}{suffix}.csv", index=False)


def summary(out):
    stats = []
    arms = {}
    for name, budget in [("initial", 1), ("multi", 8)]:
        for phase in ["", "_validation"]:
            path = out / f"{name}{phase}.csv"
            data = pd.read_csv(path, keep_default_na=False)
            for model, group in data.groupby("model"):
                for threshold in [8, 12]:
                    selected = group[group.assigned >= threshold]
                    strict = (selected.strict >= 8) & (
                        selected.strict >= 0.8 * selected.assigned
                    )
                    stats.append(
                        dict(
                            method=name,
                            series=phase or "initial",
                            model=model,
                            threshold=threshold,
                            total=len(group),
                            accepted=len(selected),
                            correct=int(selected.success.sum()),
                            strict=int(strict.sum()),
                            false_calls=int((~selected.success).sum()),
                        )
                    )
        positives = data[data.model != "null"]
        arms[name] = dict(
            score=int(((positives.assigned >= 12) & positives.success).sum()),
            inputs=["xy", "peak order", "unit_cell", "nominal calibration"],
            evidence=[
                str(path),
                "src/diffraction/validation/indexing_control.py",
                "src/diffraction/validation/simulation.py",
                "src/diffraction/indexing/reindexing.py",
                "src/diffraction/indexing/indexing.py",
            ]
            + (["src/diffraction/indexing/multi_index.py"] if budget > 1 else []),
            factors=dict(
                evaluation_population=f"200 simulated lattices with seed {seed+2}",
                metric="number of successes at the 12-spot threshold allowing a global axis swap",
                training_data=[],
                external_training_data=[],
                training_budget="no training",
                selection_protocol="at least 12 spots, with at least 8 correct indices and at least 80% correct",
                inference_budget=f"maximum number of starts is {budget}",
            ),
        )
    pd.DataFrame(stats).to_csv(out / "simulation.csv", index=False)
    (out / "evidence.json").write_text(
        json.dumps(dict(arms=arms, higher_is_better=True), indent=2, ensure_ascii=False)
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(12) as pool:
        for number in [1, 2]:
            simulations(pool, out, number)
        summary(out)
        run_real(pool, Path("results/initial"), out)
    experiment(out / "thresholds", out / "candidates.csv")


if __name__ == "__main__":
    main()
