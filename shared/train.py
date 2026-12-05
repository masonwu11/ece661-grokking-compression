"""Full-batch training loop used by every experiment.

Epoch convention: epoch e means "the parameters after e updates", and epoch 0
is the initialisation. Metrics rows, checkpoints and phase markers all use it.
"""

import json
import os
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared.checkpoints import is_checkpoint_epoch, save_checkpoint
from shared.data import make_data
from shared.device import get_device
from shared.evaluate import loss_and_accuracy
from shared.model import Transformer

REPO = Path(__file__).resolve().parent.parent
METRIC_COLUMNS = ["train_loss", "train_acc", "test_loss", "test_acc", "weight_norm"]
ACCURACY_THRESHOLD = 0.99       # defines t_mem (train) and t_gen (test), as in Power et al. (2022)


def make_optimizer(model, cfg):
    """AdamW with a single parameter group, so weight decay applies to every parameter."""
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)


def learning_rate(cfg, epoch):
    """Learning rate of the update that takes `epoch` to `epoch + 1`.

    Linear warmup over the first warmup_epochs updates, as in the reference
    code, so the very first update has learning rate 0. It is computed from the
    epoch number, so a run continued from a checkpoint needs no scheduler state.
    """
    return cfg.lr * min(epoch / cfg.warmup_epochs, 1.0)


def total_weight_norm(model):
    """L2 norm over all parameters, as a 0-dim tensor."""
    squared = sum(param.pow(2).sum() for param in model.parameters())
    return squared.sqrt()


def weight_norms(model):
    """The total L2 norm and the L2 norm of each weight matrix, as floats."""
    norms = {"total": total_weight_norm(model).item()}
    for name, matrix in model.weight_matrices().items():
        norms[name] = matrix.norm().item()
    return norms


def metrics_table(metrics, first_epoch):
    """Turn a block of metric rows (a GPU tensor) into a DataFrame with an epoch column."""
    table = pd.DataFrame(metrics.cpu().numpy(), columns=METRIC_COLUMNS)
    table.insert(0, "epoch", range(first_epoch, first_epoch + len(table)))
    return table


def append_csv(path, table):
    """Append a DataFrame to a CSV file, writing the header only if the file is new."""
    table.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.10e")


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n")


def first_epoch_reaching(table, column, threshold=ACCURACY_THRESHOLD):
    """First epoch where `column` is at least `threshold`, or None if it never is."""
    reached = table[table[column] >= threshold]
    if len(reached) == 0:
        return None
    return int(reached["epoch"].iloc[0])


def run_info(device, start_epoch):
    """Facts about this run that are not settings: code version, software, hardware, time."""
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return {
        "start_epoch": start_epoch,
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,    # None before the first commit
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none (cpu)",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def train(cfg, out_dir, model=None, optimizer=None, start_epoch=0, hooks=()):
    """Train from `start_epoch` to `cfg.epochs` and write everything to `out_dir`.

    A fresh run leaves model, optimizer and start_epoch at their defaults.
    To continue from a checkpoint (for example after pruning it), pass the
    loaded model, an optimizer holding the saved optimizer state, and the
    checkpoint's epoch.

    hooks: each one is called as hook(model, optimizer, epoch) right after the
    update that produces `epoch`, for example to re-apply a pruning mask.
    """
    out_dir = Path(out_dir)
    assert not (out_dir / "summary.json").exists(), f"{out_dir} holds a finished run; delete it to rerun"
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.csv").unlink(missing_ok=True)       # left over if an earlier attempt died
    (out_dir / "norms.csv").unlink(missing_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("highest")           # no TF32, so runs are comparable across GPUs

    device = get_device()
    data = make_data(cfg, device)
    train_tokens, train_labels = data.train
    test_tokens, test_labels = data.test

    if model is None:
        model = Transformer(cfg).to(device)
    if optimizer is None:
        optimizer = make_optimizer(model, cfg)
    for group in optimizer.param_groups:
        group["weight_decay"] = cfg.weight_decay            # the config wins over a value restored from a checkpoint

    save_json(out_dir / "config.json", {"config": asdict(cfg), "run_info": run_info(device, start_epoch)})
    torch.save({"train_idx": data.train_idx, "test_idx": data.test_idx}, out_dir / "split.pt")

    # Metrics stay on the GPU and are copied out only at checkpoint epochs.
    # Reading a number back from the GPU every step would slow training down.
    n_rows = cfg.epochs - start_epoch + 1
    metrics = torch.zeros(n_rows, len(METRIC_COLUMNS), dtype=torch.float64, device=device)
    rows_saved = 0
    start_time = time.time()

    for epoch in range(start_epoch, cfg.epochs + 1):
        row = epoch - start_epoch

        # Measure the current parameters. The train forward pass is reused for the gradient below.
        train_loss, train_acc = loss_and_accuracy(model(train_tokens), train_labels)
        with torch.no_grad():
            test_loss, test_acc = loss_and_accuracy(model(test_tokens), test_labels)
            metrics[row] = torch.stack([train_loss, train_acc, test_loss, test_acc, total_weight_norm(model)])

        if is_checkpoint_epoch(cfg, epoch):
            save_checkpoint(out_dir, model, optimizer, epoch, cfg)
            append_csv(out_dir / "norms.csv", pd.DataFrame([{"epoch": epoch, **weight_norms(model)}]))

            new_rows = metrics_table(metrics[rows_saved : row + 1], first_epoch=start_epoch + rows_saved)
            append_csv(out_dir / "metrics.csv", new_rows)
            rows_saved = row + 1

            latest = new_rows.iloc[-1]
            speed = row / (time.time() - start_time)
            print(
                f"epoch {epoch:5d} | train acc {latest.train_acc:.3f} loss {latest.train_loss:.2e}"
                f" | test acc {latest.test_acc:.3f} loss {latest.test_loss:.2e} | {speed:.0f} epochs/s",
                flush=True,
            )

        if epoch == cfg.epochs:
            break

        # One full-batch update: epoch -> epoch + 1.
        optimizer.zero_grad()
        train_loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(cfg, epoch)
        optimizer.step()

        with torch.no_grad():
            for hook in hooks:
                hook(model, optimizer, epoch + 1)

    # Written last, so its presence marks the run as finished.
    wall_time = time.time() - start_time
    table = pd.read_csv(out_dir / "metrics.csv")
    summary = {
        "t_mem": first_epoch_reaching(table, "train_acc"),
        "t_gen": first_epoch_reaching(table, "test_acc"),
        "final_train_acc": float(table["train_acc"].iloc[-1]),
        "final_test_acc": float(table["test_acc"].iloc[-1]),
        "wall_time_sec": round(wall_time, 1),
        "epochs_per_sec": round((cfg.epochs - start_epoch) / wall_time, 1),
    }
    save_json(out_dir / "summary.json", summary)
    return summary
