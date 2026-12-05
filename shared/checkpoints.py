"""Saving and loading checkpoints.

A checkpoint file holds the model weights, the optimizer state, the epoch and
the config. The optimizer state is always saved: a later experiment continues
training from these files, and restarting AdamW with empty moment estimates
would itself disturb training.
"""

from dataclasses import asdict
from pathlib import Path

import torch

from shared.config import make_config
from shared.device import get_device
from shared.model import Transformer


def is_checkpoint_epoch(cfg, epoch):
    """Save often early in training, then every ckpt_every epochs, and always at the end."""
    if epoch == cfg.epochs:
        return True
    if epoch <= cfg.ckpt_dense_until:
        return epoch % cfg.ckpt_dense_every == 0
    return epoch % cfg.ckpt_every == 0


def checkpoint_path(run_dir, epoch):
    return Path(run_dir) / "checkpoints" / f"epoch_{epoch:05d}.pt"


def checkpoint_epochs(run_dir):
    """Every epoch that has a checkpoint in this run folder, in order."""
    files = (Path(run_dir) / "checkpoints").glob("epoch_*.pt")
    return sorted(int(file.stem.removeprefix("epoch_")) for file in files)


def save_checkpoint(run_dir, model, optimizer, epoch, cfg):
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(cfg),
    }
    torch.save(checkpoint, checkpoint_path(run_dir, epoch))


def load_checkpoint(path):
    """Rebuild the model saved in a checkpoint file.

    Returns (model, checkpoint). The checkpoint dict also holds "epoch",
    "config" and the "optimizer" state for runs that continue training.
    """
    device = get_device()
    checkpoint = torch.load(path, map_location=device)
    cfg = make_config(checkpoint["config"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint
