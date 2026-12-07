"""Training settings: one dataclass, filled in from an experiment's runs.yaml."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    seed: int                       # controls both the train/test split and the weight init

    # task
    p: int = 113                    # we learn (a + b) mod p
    task: str = "add"               # "subtract" learns (a - b) mod p instead, where the order of a and b matters;
                                    # "shuffled" learns the answers of (a + b) mod p shuffled over the pairs
    train_frac: float = 0.3

    # model
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512

    # optimizer
    lr: float = 1e-3
    betas: tuple = (0.9, 0.98)
    weight_decay: float = 1.0
    warmup_epochs: int = 10         # linear learning-rate warmup, as in the reference code

    # length and checkpoints
    epochs: int = 40000             # one full-batch update per epoch
    ckpt_every: int = 100
    ckpt_dense_every: int = 10      # early training is saved more often ...
    ckpt_dense_until: int = 1000    # ... up to and including this epoch


def convert(name, value, kind):
    """Check one setting against its field type and convert it."""
    if kind is tuple:
        return tuple(float(v) for v in value)
    if kind is float:
        return float(value)         # also turns the YAML string "1e-3" into 0.001
    if kind in (int, str) and type(value) is kind:
        return value
    raise TypeError(f"{name}: expected {kind.__name__}, got {value!r}")


def make_config(settings):
    """Build a TrainConfig from a plain dict of settings."""
    kinds = {field.name: field.type for field in fields(TrainConfig)}

    unknown = sorted(set(settings) - set(kinds))
    if unknown:
        raise KeyError(f"unknown settings: {unknown}")

    converted = {}
    for name, value in settings.items():
        converted[name] = convert(name, value, kinds[name])
    return TrainConfig(**converted)


def load_runs(yaml_path):
    """Read a runs.yaml file.

    Returns (runs, debug_runs). Each maps a run name to its TrainConfig, built
    from the file's `defaults` plus that run's own overrides.
    """
    spec = yaml.safe_load(Path(yaml_path).read_text())
    defaults = spec["defaults"]

    runs = {}
    for name, overrides in spec["runs"].items():
        runs[name] = make_config({**defaults, **overrides})

    debug_runs = {}
    for name, overrides in spec.get("debug_runs", {}).items():
        debug_runs[name] = make_config({**defaults, **overrides})

    return runs, debug_runs
