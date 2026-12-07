"""Check each Q4 step of interventions.py on the seed-0 init, on the CPU. Silent when every check passes.

Adapted from Mason's q4-pilot/checks.py, plus the _keep_pos arms.

    python intervene/check_steps.py
"""

from pathlib import Path

import torch

from interventions import KEEP_POS, Run, compression_step, quantize
from shared.checkpoints import checkpoint_path, load_checkpoint

BASELINE = Path(__file__).resolve().parent.parent / "baseline" / "runs" / "seed0"


class FakeOptimizer:            # the hooks only read the learning rate of the update just made
    param_groups = [{"lr": 1e-3}]


def init_model():
    model, _ = load_checkpoint(checkpoint_path(BASELINE, 0))
    return model.cpu()


def step(model, arm, strength):
    run = Run(seed=0, arm=arm, prune_epoch=0, sparsity=strength, epochs=40000, ckpt_every=1000, weight_decay=0.0)
    return compression_step(model, run)


with torch.no_grad():
    # l1: every weight moves 1e-3 * 0.1 toward zero, or to zero if it was closer than that.
    # l1_keep_pos: the same, and the position embedding is untouched.
    for arm in ["l1", "l1_keep_pos"]:
        model = init_model()
        before = {name: weight.clone() for name, weight in model.weight_matrices().items()}
        step(model, arm, 0.1)(model, FakeOptimizer, 1)
        for name, weight in model.weight_matrices().items():
            if arm == "l1_keep_pos" and name in KEEP_POS:
                assert torch.equal(weight, before[name]), (arm, name)
                continue
            expected = before[name].sign() * (before[name].abs() - 1e-4).clamp(min=0)
            assert torch.allclose(weight, expected, atol=1e-7), (arm, name)

    # nuclear: every singular value moves 1e-3 * 100 toward zero, or to zero.
    for arm in ["nuclear", "nuclear_keep_pos"]:
        model = init_model()
        before = {name: weight.clone() for name, weight in model.weight_matrices().items()}
        step(model, arm, 100)(model, FakeOptimizer, 1)
        for name, weight in model.weight_matrices().items():
            if arm == "nuclear_keep_pos" and name in KEEP_POS:
                assert torch.equal(weight, before[name]), (arm, name)
                continue
            expected = (torch.linalg.svdvals(before[name]) - 0.1).clamp(min=0)
            assert torch.allclose(torch.linalg.svdvals(weight), expected, atol=1e-4), (arm, name)

    # rank: nothing changes before epoch 100; at the end of the ramp 90% of the singular values are gone.
    model = init_model()
    before = {name: weight.clone() for name, weight in model.weight_matrices().items()}
    hook = step(model, "rank", 0.9)
    hook(model, FakeOptimizer, 99)
    assert all(torch.equal(weight, before[name]) for name, weight in model.weight_matrices().items())
    hook(model, FakeOptimizer, 10000)
    for name, weight in model.weight_matrices().items():
        n = min(weight.shape)
        assert torch.linalg.matrix_rank(weight) == n - int(0.9 * n), name

    # qat: the live weights take at most 2**bits values per matrix. After an update they are
    # the rounding of init + update, so the full-precision copy kept the update whole.
    model = init_model()
    init = {name: weight.clone() for name, weight in model.weight_matrices().items()}
    hook = step(model, "qat", 2)
    for weight in model.weight_matrices().values():
        assert weight.unique().numel() <= 4
    update = {name: torch.randn_like(weight) * 1e-2 for name, weight in model.weight_matrices().items()}
    for name, weight in model.weight_matrices().items():
        weight += update[name]
    hook(model, FakeOptimizer, 1)
    expected = quantize({name: init[name] + update[name] for name in init}, 2)
    for name, weight in model.weight_matrices().items():
        assert weight.unique().numel() <= 4, name
        assert torch.allclose(weight, expected[name], atol=1e-6), name
