"""Train one baseline run. Run names are the entries of runs.yaml.

    python baseline/train.py seed0
"""

import sys
from pathlib import Path

from shared.config import load_runs
from shared.train import train

experiment_dir = Path(__file__).parent
runs, debug_runs = load_runs(experiment_dir / "runs.yaml")

run_name = sys.argv[1]
cfg = {**runs, **debug_runs}[run_name]
train(cfg, experiment_dir / "runs" / run_name)
