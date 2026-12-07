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

For the second question (Q4: pruning in place of weight decay), two arms prune step
by step instead of once. They start at the init with weight decay set to 0:

    iterative_magnitude smallest magnitude            all matrices together    held    <- reference of Q4
    iterative_random    random                        every matrix alike       held

Neither groks. Mason's seed-0 pilot (2026-12-07) then tried four other steps, applied
after every update; these arms run them on every seed and both tasks. For them the
`sparsity` field holds the step's strength:

    l1                  move every weight lr * s toward zero (the proximal step of L1)
    nuclear             move every singular value lr * s toward zero (soft low rank)
    rank                keep only the largest singular values, the share dropped rising to s (hard low rank)
    qat                 the forward pass sees weights rounded to s bits (quantization-aware training)
    l1_keep_pos, nuclear_keep_pos   the same, with the position embedding left alone
"""

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml

from shared.checkpoints import checkpoint_path, load_checkpoint
from shared.prune import keep_largest
from shared.train import append_csv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "measure"))     # measure/ is not a package
from compress import quantize, truncate_rank                                        # noqa: E402

MASK_EPOCH = 40000                              # the finished run whose mask the "ticket" and "memorizer" arms use
QK = ("attn.W_Q", "attn.W_K")                   # the two matrices that decide where the attention looks
IGNORES_SPARSITY = ("none", "attention_qk", "mlp_all")      # these arms have no amount, so none in their run name
ITERATIVE = ("iterative_magnitude", "iterative_random")    # prune step by step, see iterative_pruning()
RAMP_EPOCHS = 10000         # the iterative arms reach their full amount this many epochs after the prune epoch,
                            # about when the baseline groks with weight decay (mean t_gen 10,843)
PRUNE_EVERY = 100           # epochs between two pruning steps of the ramp
STEP_ARMS = ("l1", "l1_keep_pos", "nuclear", "nuclear_keep_pos", "rank", "qat")    # see compression_step()
KEEP_POS = ("pos_embed",)   # what the _keep_pos arms leave alone: the only matrix that tells a from b


# ---------------------------------------------------------------- the runs

@dataclass
class Run:
    seed: int               # which baseline run to start from
    arm: str
    prune_epoch: int        # which of its checkpoints
    sparsity: float         # fraction of weights removed (for shrink and noise: of a matching size;
                            # for the STEP_ARMS: the step's strength, e.g. bits for qat)
    epochs: int
    ckpt_every: int
    task: str = "add"       # "subtract": start from the baseline's run of this seed on (a - b) mod p
    weight_decay: float = None      # None: the baseline's own (1.0); the Q4 stages set it to 0

    @property
    def baseline(self):
        """The name of the baseline run this run starts from."""
        return f"seed{self.seed}" if self.task == "add" else f"{self.task}_seed{self.seed}"


def run_name(run):
    name = f"{run.baseline}_e{run.prune_epoch}_{run.arm}"
    if run.arm in STEP_ARMS:
        name += f"_{run.sparsity:g}"                # a strength, not a share: e.g. qat_2, nuclear_0.3
    elif run.arm not in IGNORES_SPARSITY:
        name += f"_s{round(100 * run.sparsity)}"
    if run.weight_decay is not None:
        name += f"_wd{run.weight_decay:g}"         # e.g. seed0_e0_iterative_magnitude_s90_wd0
    return name


def load_runs(yaml_path):
    """Read runs.yaml. Returns (stages, debug_runs).

    stages maps a stage name to {run name: Run}, one run for every combination
    of the stage's seeds, arms, prune epochs and sparsities. A stage may name a
    task other than addition, and a weight decay other than the baseline's.
    Its arms may also be a mapping {arm: [sparsities]}, so that each arm has its own.
    """
    spec = yaml.safe_load(Path(yaml_path).read_text())
    defaults = spec["defaults"]

    stages = {}
    for stage_name, grid in spec["stages"].items():
        if isinstance(grid["arms"], dict):
            combinations = [(seed, arm, prune_epoch, sparsity)
                            for seed in grid["seeds"]
                            for arm, sparsities in grid["arms"].items()
                            for prune_epoch in grid["prune_epochs"]
                            for sparsity in sparsities]
        else:
            combinations = itertools.product(grid["seeds"], grid["arms"], grid["prune_epochs"], grid["sparsities"])
        runs = {}
        for seed, arm, prune_epoch, sparsity in combinations:
            run = Run(seed=seed, arm=arm, prune_epoch=prune_epoch, sparsity=sparsity,
                      task=grid.get("task", "add"), weight_decay=grid.get("weight_decay"), **defaults)
            runs[run_name(run)] = run
        stages[stage_name] = runs

    debug_runs = {}
    for name, settings in spec.get("debug_runs", {}).items():
        debug_runs[name] = Run(**{**defaults, **settings})
    return stages, debug_runs


# ---------------------------------------------------------------- masks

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

    if arm in ITERATIVE or arm in STEP_ARMS:    # nothing yet: their hooks act during training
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


# ---------------------------------------------------------------- pruning step by step (Q4)

def sparsity_at(run, epoch):
    """The share of weights an iterative arm has removed by `epoch`.

    Rises from 0 at the prune epoch to run.sparsity RAMP_EPOCHS later, fast at
    first and slowly at the end: the cubic schedule of Zhu and Gupta (2017).
    """
    done = min(max((epoch - run.prune_epoch) / RAMP_EPOCHS, 0.0), 1.0)
    return run.sparsity * (1 - (1 - done) ** 3)


def iterative_pruning(model, run, out_dir):
    """A train() hook for the iterative arms.

    Every PRUNE_EVERY epochs of the ramp it prunes up to sparsity_at(epoch), and
    after every update it sets the pruned weights to zero again. A weight once
    pruned stays pruned, so each step's mask lies inside the one before. Each
    step adds a row to pruning.csv: the epoch, the target and the share of each
    matrix removed so far.
    """
    device = model.embed.device
    # The random arm ranks the weights once, with the generator of the `random` arm,
    # so a weight's turn to go is fixed in advance.
    generator = torch.Generator().manual_seed(1000 + run.seed)
    random_scores = {name: torch.rand(weight.shape, generator=generator).to(device)
                     for name, weight in model.weight_matrices().items()}
    masks = {}
    log = Path(out_dir) / "pruning.csv"
    log.unlink(missing_ok=True)                 # left over if an earlier attempt died

    def hook(model, optimizer, epoch):
        since = epoch - run.prune_epoch
        if 0 < since <= RAMP_EPOCHS and since % PRUNE_EVERY == 0:
            target = sparsity_at(run, epoch)
            if run.arm == "iterative_magnitude":
                # Weights pruned earlier are zero, so they are among the smallest again.
                scores = {name: weight.abs() for name, weight in model.weight_matrices().items()}
                new_masks = keep_largest(scores, target)
            else:
                new_masks = keep_largest(random_scores, target, per_matrix=True)
            for name, mask in new_masks.items():
                masks[name] = mask & masks[name] if name in masks else mask
            append_csv(log, pd.DataFrame([{"epoch": epoch, "target": round(target, 6), **pruned_fractions(masks)}]))
        apply_masks(model, masks)

    return hook


# ---------------------------------------------------------------- other steps in place of weight decay (Q4)
# The hooks of Mason's pilot (q4-pilot/pilot.py, 2026-12-07), with the same arithmetic.
# Only the skip option of the _keep_pos arms is new.

def l1_step(strength, skip=()):
    """After every update, move every weight lr * strength toward zero, stopping at zero."""
    def hook(model, optimizer, epoch):
        step = optimizer.param_groups[0]["lr"] * strength
        for name, weight in model.weight_matrices().items():
            if name not in skip:
                weight.copy_(weight.sign() * (weight.abs() - step).clamp(min=0))
    return hook


def nuclear_step(strength, skip=()):
    """After every update, move every singular value of each matrix lr * strength toward zero, stopping at zero."""
    def hook(model, optimizer, epoch):
        step = optimizer.param_groups[0]["lr"] * strength
        for name, weight in model.weight_matrices().items():
            if name not in skip:
                U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
                weight.copy_((U * (S - step).clamp(min=0)) @ Vh)
    return hook


def rank_step(run):
    """After every update, keep only the largest singular values of each matrix.

    The share dropped follows the pruning ramp: sparsity_at(), raised every PRUNE_EVERY epochs.
    """
    def hook(model, optimizer, epoch):
        share = sparsity_at(run, epoch // PRUNE_EVERY * PRUNE_EVERY)
        if share == 0:              # before the first step of the ramp: leave the weights exactly as they are
            return
        weights = model.weight_matrices()
        for name, truncated in truncate_rank(weights, share).items():
            weights[name].copy_(truncated)
    return hook


@torch.no_grad()
def qat_step(model, bits):
    """Round the live weights to `bits` bits now and after every update; a full-precision copy takes the updates.

    The gradient is taken at the rounded weights and applied to the copy as if
    rounding were not there (the straight-through estimator). The rounding is
    the quantizer of measure/compress.py: 2**bits evenly spaced values between
    each matrix's min and max.
    """
    weights = model.weight_matrices()
    full = {name: weight.detach().clone() for name, weight in weights.items()}
    shown = {}

    def show_rounded():
        shown.update(quantize(full, bits))
        for name, weight in weights.items():
            weight.copy_(shown[name])

    def hook(model, optimizer, epoch):
        for name, weight in weights.items():
            full[name] += weight - shown[name]          # the update the optimizer just made
        show_rounded()

    show_rounded()
    return hook


def compression_step(model, run):
    """The train() hook of one of the STEP_ARMS. For qat, call it before training: it rounds the weights at once."""
    if run.arm in ("l1", "l1_keep_pos"):
        return l1_step(run.sparsity, skip=KEEP_POS if run.arm.endswith("_keep_pos") else ())
    if run.arm in ("nuclear", "nuclear_keep_pos"):
        return nuclear_step(run.sparsity, skip=KEEP_POS if run.arm.endswith("_keep_pos") else ())
    if run.arm == "rank":
        return rank_step(run)
    if run.arm == "qat":
        return qat_step(model, int(run.sparsity))
    raise ValueError(f"not a step arm: {run.arm}")
