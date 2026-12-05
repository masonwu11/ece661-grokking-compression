"""Read back what a training run wrote."""

import json
from pathlib import Path

import pandas as pd


def load_run(run_dir):
    """Returns (metrics, summary) for one run folder.

    metrics is a DataFrame with one row per epoch. summary is the dict from
    summary.json, or an empty dict while the run is still going.
    """
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "metrics.csv")

    summary = {}
    if (run_dir / "summary.json").exists():
        summary = json.loads((run_dir / "summary.json").read_text())
    return metrics, summary
