"""Continue one baseline run from a plateau checkpoint, after an intervention.

    python intervene/train.py seed0_e3000_random_s50
    python intervene/train.py seed0_e0_iterative_magnitude_s90_wd0     # Q4: from the init, without weight decay
"""

import sys
from dataclasses import asdict, replace
from pathlib import Path

from interventions import (ITERATIVE, STEP_ARMS, compression_step, held_masks, hold_at_zero, intervene,
                           iterative_pruning, load_runs, pruned_fractions)
from shared.checkpoints import checkpoint_path, load_checkpoint
from shared.config import make_config
from shared.data import make_data
from shared.device import get_device
from shared.evaluate import evaluate
from shared.train import make_optimizer, save_json, total_weight_norm, train

experiment_dir = Path(__file__).parent
stages, debug_runs = load_runs(experiment_dir / "runs.yaml")
all_runs = dict(debug_runs)
for stage_runs in stages.values():
    all_runs.update(stage_runs)

run_name = sys.argv[1]
run = all_runs[run_name]
out_dir = experiment_dir / "runs" / run_name

# Start from the baseline run of the same seed: its weights, its optimizer
# state and its settings (the task too). Only the length and the checkpoint schedule differ.
baseline_dir = experiment_dir.parent / "baseline" / "runs" / run.baseline
model, checkpoint = load_checkpoint(checkpoint_path(baseline_dir, run.prune_epoch))
cfg = replace(make_config(checkpoint["config"]), epochs=run.epochs, ckpt_every=run.ckpt_every, ckpt_dense_until=0)
if run.weight_decay is not None:            # the Q4 stages: train() puts it into the optimizer
    cfg = replace(cfg, weight_decay=run.weight_decay)
optimizer = make_optimizer(model, cfg)
optimizer.load_state_dict(checkpoint["optimizer"])


def measure(model, data):
    return {
        "train_acc": evaluate(model, data.train)[1],
        "test_acc": evaluate(model, data.test)[1],
        "weight_norm": total_weight_norm(model).item(),
    }


data = make_data(cfg, get_device())
before = measure(model, data)
masks = intervene(model, run, baseline_dir)

held = held_masks(run.arm, masks)
hooks = [hold_at_zero(held)] if held else []
if run.arm in ITERATIVE:
    hooks.append(iterative_pruning(model, run, out_dir))
elif run.arm in STEP_ARMS:
    hooks.append(compression_step(model, run))     # qat rounds the weights here, so `after` sees them rounded
after = measure(model, data)

out_dir.mkdir(parents=True, exist_ok=True)
save_json(out_dir / "intervention.json", {
    "run": asdict(run),
    "before": before,
    "after": after,
    "pruned_fraction": pruned_fractions(masks),
})

train(cfg, out_dir, model, optimizer, start_epoch=run.prune_epoch, hooks=hooks)
