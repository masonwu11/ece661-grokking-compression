"""Modular arithmetic data: every pair (a, b) with label (a + b) mod p, split into train and test.

With cfg.task == "subtract" the label is (a - b) mod p. The pairs and the split stay the same.
With cfg.task == "shuffled" the labels of (a + b) mod p are shuffled over all pairs: a table
the model can memorize, with nothing in it to generalize.
"""

from dataclasses import dataclass

import torch


@dataclass
class Data:
    train: tuple                # (tokens [n_train, 3], labels [n_train])
    test: tuple                 # (tokens [n_test, 3], labels [n_test])
    train_idx: torch.Tensor     # which pairs are in train; pair (a, b) has index a * p + b
    test_idx: torch.Tensor


def make_data(cfg, device):
    """Build all p * p examples and split them with a permutation seeded by cfg.seed."""
    p = cfg.p
    a = torch.arange(p).repeat_interleave(p)        # 0, 0, ..., 0, 1, 1, ...
    b = torch.arange(p).repeat(p)                   # 0, 1, ..., p-1, 0, 1, ...
    equals = torch.full_like(a, p)                  # token id p is the "=" sign
    tokens = torch.stack([a, b, equals], dim=1)     # [p*p, 3]
    if cfg.task in ("add", "shuffled"):
        labels = (a + b) % p                        # [p*p]
    elif cfg.task == "subtract":
        labels = (a - b) % p
    else:
        raise ValueError(f"unknown task: {cfg.task}")

    # The split has its own generator, so it never depends on other random calls.
    generator = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(p * p, generator=generator)
    if cfg.task == "shuffled":
        # Drawn after the split, so the split is the one this seed has on the other tasks.
        labels = labels[torch.randperm(p * p, generator=generator)]
    n_train = int(cfg.train_frac * p * p)
    train_idx = order[:n_train]
    test_idx = order[n_train:]

    # Training is full batch, so everything lives on the device from the start.
    train = (tokens[train_idx].to(device), labels[train_idx].to(device))
    test = (tokens[test_idx].to(device), labels[test_idx].to(device))
    return Data(train, test, train_idx, test_idx)
