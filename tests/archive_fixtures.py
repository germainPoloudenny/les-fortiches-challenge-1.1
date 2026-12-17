"""Check prerequisites for tests that use historical project archives."""

from pathlib import Path
from unittest import skipUnless


def archives(*names):
    missing = [name for name in names if not Path(name).is_file()]
    return skipUnless(
        not missing, "Missing historical archives — " + ", ".join(missing)
    )


INITIAL = "results/initial/candidates.csv"
MULTI = (
    "results/reindexing/candidates.csv",
    "results/reindexing/thresholds/12/choices.csv",
)
MEASUREMENTS = (*MULTI, "results/integration_v2/measurements.csv")
IMAGES = (
    "data/raw.zip",
    "results/initial/frames.csv",
    "results/initial/peaks.csv",
    "results/reindexing/orientations.csv",
)
