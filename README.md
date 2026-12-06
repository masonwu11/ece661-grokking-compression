# Tracking and inducing grokking with compression

ECE 661 (Fall 2026) final project, Group 30: Mason Wu, Alisha Zhang.

A 1-layer transformer trained on (a + b) mod 113 first memorizes its training set, then generalizes thousands of epochs later ("grokking"). Both phases reach about 100% training accuracy, so training accuracy cannot tell them apart. We use compression (pruning, quantization, low-rank truncation) to tell memorization from generalization using only training data, and to test whether compressing during training changes when grokking happens.

## Layout

The repo is organized by experiment. Code used by more than one experiment lives in `shared/`.

| Folder | What it is | Makes |
|---|---|---|
| `shared/` | config, data, model, training loop, checkpoints, Slurm helpers, plotting | |
| `baseline/` | reproduces grokking: 5 seeds, each with a no-weight-decay control; the same seeds on subtraction | `baseline/figures/grokking_seed0`, `baseline/figures/all_seeds`, `baseline/figures/phase_table.csv`, `baseline/figures/subtract_all_seeds` |
| `measure/` | compresses a copy of each baseline checkpoint and tests it, with no training: how compressible is the model at each point? (not built yet) | |
| `intervene/` | compresses the model and keeps training. Built: changes a plateau checkpoint once (pruning arms and controls); see its README. Not built: a compression step in place of weight decay (stretch goal) | `intervene/figures/stage1_*`, `time_sweep`, `amount_sweep`, `subtract_time_to_grok`, `subtract_time_sweep` |
| `docs/` | proposal, course guidelines and project list | |

## Setup

```bash
conda env create -f environment.yml        # creates the env "661project" (Python 3.11)
conda activate 661project
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .                            # makes `shared` importable from every folder
python -m ipykernel install --user --name 661project
python -m shared.check_env                  # prints the GPU and runs a small computation on it
```

The `cu128` build of PyTorch runs on RTX 2080 Ti, A5000/A6000 and RTX 50-series cards. It does not run on a Tesla P100; for one of those, use the `cu126` index with the same version.

## Running the baseline

Open `baseline/baseline.ipynb` with the `661project` kernel and go top to bottom:

1. **Launch** submits one Slurm job array with one task per run: five seeds (`seed0` to `seed4`) and a no-weight-decay control for each (`no_wd_seed0` to `no_wd_seed4`). Each task gets its own GPU, and the tasks keep running if you disconnect.
2. **Monitor** shows each job's state and progress. Re-run it whenever you like.
3. **Analyze** makes the figures and the table of phase markers once every run is done.

Finished, queued and running runs are skipped at launch. To redo a finished run, delete its folder under `baseline/runs/`.

Without Slurm, run one run directly; this is also the quickest way to debug:

```bash
python baseline/train.py smoke             # 300 epochs
python baseline/train.py seed0             # 40,000 epochs
```

Runs are defined in `baseline/runs.yaml`: a `defaults` block plus per-run overrides. There are no command-line flags.

### Baseline results

Each run takes 6 to 10 minutes on an RTX 2080 Ti (70 to 105 epochs per second, depending on the node).

| Run | `t_mem` | `t_gen` | Plateau (epochs) | Final test accuracy | Its control's final test accuracy |
|---|---|---|---|---|---|
| `seed0` | 135 | 14,172 | 14,037 | 100% | 1.5% |
| `seed1` | 137 | 10,566 | 10,429 | 100% | 5.0% |
| `seed2` | 136 | 10,397 | 10,261 | 100% | 4.7% |
| `seed3` | 134 | 10,994 | 10,860 | 100% | 0.9% |
| `seed4` | 138 | 8,088 | 7,950 | 100% | 6.9% |

All five seeds memorize within about 140 epochs and generalize 8,000 to 14,000 epochs later; Nanda et al. report roughly 10,000. Total weight norm falls from about 58 at `t_mem` to between 37 and 40 at `t_gen`.

Each seed has a control, `no_wd_<seed>`, with the same seed (so the same split and init) and weight decay 0. Every control memorizes just as fast (`t_mem` 124 to 128) and never generalizes: its test accuracy is flat from epoch 1,000 on, at 1% to 7% depending on the seed.

The full table is in `baseline/figures/phase_table.csv`.

#### Our markers and the paper's

`t_mem` and `t_gen` are 99% accuracy thresholds, the convention from Power et al. (2022). The paper has no such markers. It describes three phases read from its curves (memorization until about epoch 1,400, then circuit formation, then cleanup), and its Figure 21 uses the epoch at which a loss falls below 1e-6. The phase table has loss-based columns to compare with that:

| Run | Train loss < 1e-6 | Test-loss peak | Test loss < 1e-6 |
|---|---|---|---|
| `seed0` | 1,171 | 1,401 | not by 40,000 |
| `seed1` | 1,175 | 1,434 | 24,663 |
| `seed2` | 1,166 | 1,412 | 15,300 |
| `seed3` | 1,168 | 1,356 | 12,089 |
| `seed4` | 1,169 | 1,392 | 9,424 |

So `t_mem` marks when train accuracy saturates, not when memorization ends. The model keeps memorizing (train loss falling, test loss rising) until about epoch 1,400, which is where the paper puts the end of memorization. `seed0` reaches 100% test accuracy at epoch 16,888, but its test loss is still falling at epoch 40,000 (4.5e-5).

### A second task: subtraction

`subtract_seed0` to `subtract_seed4` train the same five seeds on (a - b) mod 113 (`task: subtract` in `runs.yaml`; section 4 of the notebook). Each has the train/test split and the initial weights of its addition run, so only the labels differ. Addition does not care about the order of a and b and subtraction does, which is what `intervene/` uses these runs for. They have no no-weight-decay controls.

| Run | `t_mem` | `t_gen` | Test-loss peak | Final test accuracy |
|---|---|---|---|---|
| `subtract_seed0` | 137 | 15,162 | 1,447 | 100% |
| `subtract_seed1` | 146 | 15,778 | 1,446 | 100% |
| `subtract_seed2` | 144 | 18,550 | 1,373 | 100% |
| `subtract_seed3` | 143 | 15,685 | 1,434 | 100% |
| `subtract_seed4` | 142 | 18,070 | 1,442 | 100% |

Subtraction memorizes as fast as addition and groks later in every seed (15,162 to 18,550 against 8,088 to 14,172).

### Slurm settings

`shared/slurm.py` is written for the Duke CS cluster. The settings are constants at the top of that file: partition `compsci-gpu`, one `rtx_2080` GPU, 2 CPUs, 8 GB, 1 hour per run, and at most 16 runs of one array at a time. Every run uses the same GPU type so that all results come from the same hardware.

Each call to `submit()` sends one job array, so `scancel <array job id>` stops everything that call started. The run names of an array are listed in `<experiment>/logs/<array name>.txt`, and each run writes its own log to `<experiment>/logs/<run name>-<array job id>.out`. (The baseline's own runs were submitted before this, as one job each.)

## Pruning during the plateau

Can pruning during the plateau make the model generalize earlier? `intervene/` loads a baseline checkpoint of each seed (epoch 3,000 unless stated), changes the model once, and keeps training. One reference arm (global magnitude pruning of 50%, held at zero) is compared with arms that each change one thing about it, and with controls that remove nothing. Open `intervene/in_the_plateau.ipynb`; the design, the full table and the limits are in `intervene/README.md`.

At epoch 3,000 and 50% (15 arms, 5 seeds, 75 runs). The number is the epochs from the intervention to grokking, relative to the same seed left unpruned (median over seeds):

| Arm | Relative time to grok | In short |
|---|---|---|
| global magnitude, held (reference) | 0.47 | about twice as fast, in every seed |
| random mask, held | 0.54 | as good on average, less consistent |
| mask of the grokked model, held | 0.05 | groks 320 to 500 epochs after pruning; needs the finished run |
| mask of a model that only memorizes, held | 1.29 | delays grokking in every seed |
| magnitude, one threshold per matrix | 2.93 | delays grokking in every seed |
| the reference mask without its `W_Q` and `W_K` part | 1.91 | delays grokking in every seed |
| only `W_Q` and `W_K` removed | 0.26 | about four times as fast, in every seed |
| half the MLP neurons removed | 0.77 | |
| the whole MLP removed | never | memorizes again, never generalizes |
| global magnitude, released | 0.73 | slower than held |
| random mask, released | 0.32 | faster than held |
| `W_Q` and `W_K` removed, plus the released random mask | 0.15 | the fastest arm that does not use the final model |
| weights shrunk, nothing removed | 0.83 | |
| noise added, nothing removed | 0.66 | |

So pruning during the plateau does bring grokking forward, but which weights go matters far more than their magnitude. The reference arm works because a global threshold happens to delete `W_Q` and `W_K`: that makes the attention close to uniform, so the model treats (a, b) and (b, a) alike. The rest of its mask, applied alone, delays grokking twofold.

![Time to grok for every arm and seed](intervene/figures/stage1_time_to_grok.png)

Two sweeps (260 more runs) vary the prune epoch and the amount. Same number, median over five seeds:

| Pruned at epoch (50%) | 0 | 200 | 400 | 600 | 800 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| global magnitude, held (reference) | 1.96 | 2.04 | 2.20 | 2.17 | 1.91 | 1.82 | 1.28 | 0.47 | 0.37 | 0.38 |
| random mask, held | 1.44 | 1.10 | 1.15 | 0.97 | 0.95 | 0.94 | 0.68 | 0.54 | 0.53 | 0.41 |
| mask of the grokked model, held | 0.07 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.05 | 0.05 | 0.06 | 0.06 |
| only `W_Q` and `W_K` removed | 0.39 | 0.35 | 0.34 | 0.34 | 0.32 | 0.31 | 0.28 | 0.26 | 0.25 | 0.27 |

| Amount pruned (epoch 3,000) | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| global magnitude, held (reference) | 1.13 | 1.20 | 1.37 | 1.17 | 0.47 | 0.42 | 0.42 | 0.33 | 1.86 |
| random mask, held | 0.84 | 0.78 | 0.71 | 0.59 | 0.54 | 0.56 | 2.15 | never | never |

- The reference arm helps only in a window: from epoch 3,000 on, with 50% to 80% removed. Earlier or lighter, it delays grokking in every seed, about twofold near `t_mem`. It helps only where its threshold removes at least 99% of `W_Q`.
- Removing `W_Q` and `W_K` helps at any epoch, also before training starts. That speed-up comes from the task being commutative, not from the plateau.
- The random mask is the arm that needs the plateau: it helps in every seed only from epoch 2,000 on, and only up to about 60% of the weights.

![Time to grok against the prune epoch](intervene/figures/time_sweep.png)

Five of the arms were repeated on (a - b) mod 113, where the order of a and b matters (25 more runs, epoch 3,000, 50%). Same number:

| Arm | Addition | Subtraction | On subtraction |
|---|---|---|---|
| global magnitude, held (reference) | 0.47 | 1.08 | no speed-up: faster in one seed of five |
| the reference mask without its `W_Q` and `W_K` part | 1.91 | 2.49 | slower in every seed, and one never groks |
| only `W_Q` and `W_K` removed | 0.26 | never | stops at 85% train accuracy in every seed |
| random mask, held | 0.54 | 0.73 | faster in every seed |
| mask of the grokked model, held | 0.05 | never | groks in one seed of five |

- The three fastest of these arms on addition remove all or nearly all of `W_Q`, which makes the model treat (a, b) and (b, a) alike. Addition allows that and subtraction does not, so those speed-ups do not carry over.
- The mask of the grokked subtraction model removes every `W_Q` weight in three seeds, although that model needs them. Weight decay makes them small, and a magnitude threshold treats small as unused.
- The random mask is the only one of the five that brings grokking forward on both tasks.
- It needs the plateau on both (45 more runs: the random mask on subtraction at the other prune epochs). It is faster than unpruned in every seed only from epoch 2,000 on. Applied at the init, it delays grokking in four of five seeds on addition and prevents it in four of five on subtraction.

![Time to grok on addition and on subtraction](intervene/figures/subtract_time_to_grok.png)

## What a run writes

Each run writes to `baseline/runs/<run_name>/`:

| File | Content |
|---|---|
| `config.json` | every setting, plus git commit, PyTorch version, GPU and start time |
| `split.pt` | `train_idx` and `test_idx`; pair (a, b) has index a * 113 + b |
| `metrics.csv` | one row per epoch: train/test loss and accuracy, total weight norm |
| `norms.csv` | at each checkpoint: total L2 norm and the L2 norm of each weight matrix |
| `checkpoints/epoch_XXXXX.pt` | model weights, optimizer state, epoch, config (not committed) |
| `summary.json` | `t_mem`, `t_gen`, final accuracies, run time. Written last, so it marks the run as finished |

Conventions:

- **Epoch e means the parameters after e updates.** Epoch 0 is the initialization. Metrics, checkpoints and phase markers all use this.
- **Checkpoints** are saved every 10 epochs up to epoch 1,000 and every 100 after that: 491 files, about 1.3 GB per run.
- **`t_mem`** is the first epoch with train accuracy of at least 99%; **`t_gen`** is the same for test accuracy, or null if never reached. The plateau is the stretch between them.

## Using a checkpoint

```python
from shared.checkpoints import checkpoint_path, load_checkpoint
from shared.data import make_data
from shared.device import get_device
from shared.config import make_config
from shared.evaluate import evaluate

model, checkpoint = load_checkpoint(checkpoint_path("baseline/runs/seed0", 5000))
data = make_data(make_config(checkpoint["config"]), get_device())
loss, accuracy = evaluate(model, data.train)

model.weight_matrices()     # {"embed": ..., "attn.W_Q": ..., "mlp.W_in": ..., "unembed": ...}
```

Checkpoints are too large for git, so a fresh clone has each run's small files but no `checkpoints/` folders. On the same cluster, link each run's checkpoints to an existing copy instead of retraining (from the repo root):

```bash
for run in /path/to/other/clone/baseline/runs/*seed*; do
    ln -s $run/checkpoints baseline/runs/$(basename $run)/checkpoints
done
```

On another machine, rerun the baseline; the same seeds give the same split and the same init, but the epoch at which a run groks can differ slightly between GPU types.

## Reference

The baseline follows Nanda et al. (2023), "Progress measures for grokking via mechanistic interpretability" (arXiv 2301.05217), implemented in plain PyTorch. The weight initialization, AdamW settings and 10-epoch learning-rate warmup were taken from the authors' released code: `transformers.py` in [mechanistic-interpretability-grokking/progress-measures-paper](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper).

Where we differ from that code, on purpose:

- The unembedding has 113 outputs, not 114 (no logit for the "=" token). The paper's text describes 113.
- The loss is computed in float64.
- We train for 40,000 epochs, the number in the paper's text, instead of the script's default of 50,000.
- The train/test split comes from a seeded PyTorch permutation, so it is a different 30% of the pairs.

## License

MIT, see `LICENSE`.
