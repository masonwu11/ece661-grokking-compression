"""The runs of this experiment and what each arm does to the model.

Every pruning arm starts from one reference arm and changes one thing:

    arm                 criterion (which weights)     scope (where)            after pruning
    magnitude_global    smallest magnitude            all matrices together    held at zero    <- reference
    random              random                        every matrix alike       held
    ticket              smallest in the grokked model all matrices together    held
    magnitude_layer     smallest magnitude            each matrix separately   held
    attention_qk        all of W_Q and W_K            two whole matrices       held
    neurons             least important MLP neurons   whole neurons            held
    magnitude_release   smallest magnitude            all matrices together    free to regrow
    random_release      random                        every matrix alike       free to regrow

Added after Stage 1, to test its explanations:

    magnitude_keep_qk   the reference arm's mask with W_Q and W_K left alone      held
    memorizer           smallest in the memorizing (no-weight-decay) model        held
    mlp_all             every MLP neuron: the other whole part that can go        held
    attention_qk_plus_random   all of W_Q and W_K (held) and a random part of the rest (free to regrow)

Three controls remove nothing: none, shrink (smaller weights) and noise.
"""

import itertools
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from shared.checkpoints import checkpoint_path, load_checkpoint

MASK_EPOCH = 40000                              # the finished run whose mask the "ticket" and "memorizer" arms use
QK = ("attn.W_Q", "attn.W_K")                   # the two matrices that decide where the attention looks
IGNORES_SPARSITY = ("none", "attention_qk", "mlp_all")      # these arms have no amount, so none in their run name


# ---------------------------------------------------------------- the runs

@dataclass
class Run:
    seed: int               # which baseline run to start from
    arm: str
    prune_epoch: int        # which of its checkpoints
    sparsity: float         # fraction of weights removed (for shrink and noise: of a matching size)
    epochs: int
    ckpt_every: int
    task: str = "add"       # "subtract": start from the baseline's run of this seed on (a - b) mod p

    @property
    def baseline(self):
        """The name of the baseline run this run starts from."""
        return f"seed{self.seed}" if self.task == "add" else f"{self.task}_seed{self.seed}"


def run_name(run):
    name = f"{run.baseline}_e{run.prune_epoch}_{run.arm}"
    if run.arm not in IGNORES_SPARSITY:
        name += f"_s{round(100 * run.sparsity)}"
    return name


def load_runs(yaml_path):
    """Read runs.yaml. Returns (stages, debug_runs).

    stages maps a stage name to {run name: Run}, one run for every combination
    of the stage's seeds, arms, prune epochs and sparsities. A stage may name a
    task other than addition.
    """
    spec = yaml.safe_load(Path(yaml_path).read_text())
    defaults = spec["defaults"]

    stages = {}
    for stage_name, grid in spec["stages"].items():
        runs = {}
        for seed, arm, prune_epoch, sparsity in itertools.product(
            grid["seeds"], grid["arms"], grid["prune_epochs"], grid["sparsities"]
        ):
            run = Run(seed=seed, arm=arm, prune_epoch=prune_epoch, sparsity=sparsity,
                      task=grid.get("task", "add"), **defaults)
            runs[run_name(run)] = run
        stages[stage_name] = runs

    debug_runs = {}
    for name, settings in spec.get("debug_runs", {}).items():
        debug_runs[name] = Run(**{**defaults, **settings})
    return stages, debug_runs


# ---------------------------------------------------------------- masks

def keep_largest(scores, sparsity, per_matrix=False):
    """Masks (True = keep) that drop the lowest-scoring fraction `sparsity`.

    scores: {matrix name: a score for every weight}. Normally one threshold is
    shared by all matrices; with per_matrix each matrix gets its own.
    """
    if per_matrix:
        return {name: keep_largest({name: score}, sparsity)[name] for name, score in scores.items()}

    every_score = torch.cat([score.flatten() for score in scores.values()])
    n_dropped = int(sparsity * every_score.numel())
    threshold = every_score.kthvalue(n_dropped).values      # the n_dropped-th smallest score
    return {name: score > threshold for name, score in scores.items()}


def neuron_masks(model, sparsity):
    """Masks that remove whole MLP neurons, the ones with the smallest |W_in row| * |W_out column|."""
    mlp = model.mlp
    importance = mlp.W_in.norm(dim=1) * mlp.W_out.norm(dim=0)               # [d_mlp]
    keep = keep_largest({"neurons": importance}, sparsity)["neurons"]       # [d_mlp]
    return {
        "mlp.W_in": keep[:, None].expand_as(mlp.W_in),
        "mlp.b_in": keep,
        "mlp.W_out": keep[None, :].expand_as(mlp.W_out),
    }


def apply_masks(model, masks):
    """Set every weight whose mask entry is False to zero."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, mask in masks.items():
            params[name].mul_(mask)


def hold_at_zero(masks):
    """A train() hook that zeroes the pruned weights again after every update."""
    def hook(model, optimizer, epoch):
        apply_masks(model, masks)
    return hook


def pruned_fractions(masks):
    """{parameter name: fraction of its entries that the masks remove}"""
    return {name: round(1 - mask.float().mean().item(), 4) for name, mask in masks.items()}


# ---------------------------------------------------------------- the arms

@torch.no_grad()
def intervene(model, run, baseline_dir):
    """Change the model in place the way run.arm says.

    Returns the masks of the weights it removed, {} for the controls.
    """
    arm, sparsity = run.arm, run.sparsity
    weights = model.weight_matrices()                           # the nine matrices; biases are left alone
    device = model.embed.device
    # For the random and noise arms. Not seeded with run.seed itself: that stream
    # produced the initial weights, so draws from it would be correlated with them.
    generator = torch.Generator().manual_seed(1000 + run.seed)

    if arm == "none":
        return {}

    if arm == "shrink":         # the same L2 norm as after a random mask, but no zeros
        for weight in weights.values():
            weight.mul_((1 - sparsity) ** 0.5)
        return {}

    if arm == "noise":          # as large a change as a random mask, but no zeros
        for weight in weights.values():
            noise = torch.randn(weight.shape, generator=generator).to(device)
            weight.add_(noise * (sparsity * weight.pow(2).mean()).sqrt())
        return {}

    if arm in ("magnitude_global", "magnitude_release"):
        masks = keep_largest({name: weight.abs() for name, weight in weights.items()}, sparsity)

    elif arm == "magnitude_layer":
        masks = keep_largest({name: weight.abs() for name, weight in weights.items()}, sparsity, per_matrix=True)

    elif arm in ("random", "random_release", "attention_qk_plus_random"):
        scores = {name: torch.rand(weight.shape, generator=generator).to(device) for name, weight in weights.items()}
        masks = keep_largest(scores, sparsity, per_matrix=True)
        if arm == "attention_qk_plus_random":       # the same random mask, and all of W_Q and W_K
            for name in QK:
                masks[name] = torch.zeros_like(weights[name], dtype=torch.bool)

    elif arm == "magnitude_keep_qk":    # the reference arm's mask, but W_Q and W_K are left alone
        masks = keep_largest({name: weight.abs() for name, weight in weights.items()}, sparsity)
        for name in QK:
            del masks[name]

    elif arm in ("ticket", "memorizer"):
        # ticket: which weights are large once this same seed has grokked.
        # memorizer: the same for its no-weight-decay control, which only ever memorizes.
        source_dir = baseline_dir if arm == "ticket" else baseline_dir.with_name(f"no_wd_{baseline_dir.name}")
        finished, _ = load_checkpoint(checkpoint_path(source_dir, MASK_EPOCH))
        masks = keep_largest({name: weight.abs() for name, weight in finished.weight_matrices().items()}, sparsity)

    elif arm == "attention_qk":
        masks = {name: torch.zeros_like(weights[name], dtype=torch.bool) for name in QK}

    elif arm == "neurons":
        masks = neuron_masks(model, sparsity)

    elif arm == "mlp_all":      # every neuron, so the MLP adds nothing but a constant
        masks = neuron_masks(model, 1.0)

    else:
        raise ValueError(f"unknown arm: {arm}")

    apply_masks(model, masks)
    return masks


def held_masks(arm, masks):
    """The part of the arm's masks that stays at zero for the rest of training."""
    if arm.endswith("_release"):
        return {}
    if arm == "attention_qk_plus_random":       # the random part is free to regrow
        return {name: masks[name] for name in QK}
    return masks
