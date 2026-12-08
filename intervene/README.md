# intervene

Compress the model, then keep training. (`measure/` is the other half of the project: it compresses a copy of a checkpoint and trains nothing.)

| Question | Stages in `runs.yaml` | Notebook | |
|---|---|---|---|
| Can pruning during the plateau make the model generalize earlier? (the TA's Q2) | `stage1`, `stage1_added`, `time`, `amount`, `subtract`, `subtract_time` | `in_the_plateau.ipynb` | done |
| Does the model still grok when a compression step replaces weight decay? (Q4, stretch goal) | `without_wd`, `without_wd_subtract` | `without_weight_decay.ipynb` | done, see the end of this file |

Everything below, up to "Not built", is about the first question.

Each run loads a baseline checkpoint from the plateau (the model has memorized the training set but does not generalize yet), changes the model once, and keeps training with the baseline's own settings and weight decay.

The question: does the model grok earlier than the same seed left alone?

**The answer, in short.** Yes, but it depends on which weights are removed, on when, and on the task. Of the five arms run on two tasks, a random mask is the only one that brought grokking forward on both: pruned at epoch 3,000 with 50% removed, it takes 0.54 of the unpruned time on (a + b) mod 113 and 0.73 on (a - b) mod 113, and is faster in every seed. On both tasks it does so only once the plateau is under way: in every seed only from epoch 2,000 on. Applied at the init, it delays grokking in four of five seeds on addition and prevents it in four of five on subtraction. The faster arms on addition all remove `W_Q`, the query matrix, which makes the model treat (a, b) and (b, a) alike. Addition allows that. There, global magnitude pruning (the HW4 recipe) about halves the time to grok wherever its one threshold wipes out `W_Q` (from epoch 3,000 on, with 50% to 80% removed) and delays grokking everywhere else; removing `W_Q` and `W_K` on purpose is faster at any epoch; and the grokked model's own mask is fastest. On subtraction, where the order matters, the same three arms give no speed-up, no grokking at all, and grokking in one seed of five. 405 runs, five seeds; the numbers are below.

## Design

There is one **reference arm**, the recipe of HW4 Lab 2 applied to a plateau checkpoint: rank all weights by magnitude with one global threshold (Lab 2e), remove 50%, and hold them at zero while training continues (Lab 2c). Every other arm changes one thing about it.

| Axis | Arm | Differs from the reference by | Where the idea comes from |
|---|---|---|---|
| reference | `magnitude_global` | | HW4 Lab 2(c), 2(e) |
| criterion: which weights are removed | `random` | a random mask, the same fraction of every matrix | the usual control for a pruning criterion |
| | `ticket` | the global magnitude mask of the same seed's grokked model (epoch 40,000) | Grokking Tickets (Minegishi et al.), here applied to the plateau weights without rewinding to the init |
| scope: where the threshold applies | `magnitude_layer` | one threshold per matrix | HW4 Lab 2(b) |
| | `attention_qk` | removes all of `W_Q` and `W_K`, nothing else | structured pruning (Lectures 14, 16) |
| | `neurons` | removes half the MLP neurons, the ones with the smallest `‖W_in row‖ · ‖W_out column‖` | structured pruning; the score used by HW4's `prune_ffn` |
| after pruning | `magnitude_release` | pruned once, then free to regrow | HW4 Lab 2(d) |
| | `random_release` | a random mask, pruned once, then free to regrow | |
| controls, nothing removed | `none` | continues unpruned | |
| | `shrink` | multiplies every matrix by √0.5, the norm a random 50% mask leaves | weight norm as the cause of grokking (Omnigrok) |
| | `noise` | adds Gaussian noise as large as the change a random 50% mask makes | the proposal's "any similar disruption" |

Stage 1 runs all eleven arms at epoch 3,000 and 50% on the five baseline seeds: 55 runs. The other two axes, the prune epoch and the amount pruned, are the `time` and `amount` stages below.

### Added after Stage 1

Four more arms test Stage 1's explanations, at the same epoch and amount:

| Arm | What it removes | What it tests |
|---|---|---|
| `magnitude_keep_qk` | the reference arm's own mask, with `W_Q` and `W_K` left alone (held) | whether deleting `W_Q` and `W_K` is what makes the reference arm work |
| `memorizer` | the global magnitude mask of the same seed's no-weight-decay run at epoch 40,000 (held) | the counterpart of `ticket`: a mask chosen by a model that only memorizes |
| `mlp_all` | every MLP neuron (held) | the other whole part that can be removed, see below |
| `attention_qk_plus_random` | all of `W_Q` and `W_K` (held), and on every other matrix the same random mask as `random_release` (free to regrow) | whether the two fastest arms that do not use the final model add up |

**Removing a whole part.** `attention_qk` is not a hand-picked pair of matrices: it is one of only two parts of this network that can be removed whole.

| Part | Matrices | Removed whole and held at zero |
|---|---|---|
| embeddings | `embed`, `pos_embed` | cannot work: the output no longer depends on a and b |
| attention, where to look (Lecture 10: query and key) | `W_Q`, `W_K` | `attention_qk` |
| attention, what to copy (value and output) | `W_V`, `W_O` | cannot work: the "=" position receives nothing from a and b |
| MLP | `W_in`, `W_out` | `mlp_all` |
| unembedding | `unembed` | cannot work: every output is zero |

`W_Q` and `W_K` are also the part that training itself shrinks. They start with the same norm as `W_V` and `W_O` (11.3) and are at about 5 by epoch 3,000, when `W_V` and `W_O` are near 21. That is why a global magnitude threshold lands on them.

### Stages

| Stage in `runs.yaml` | Arms | Prune epochs | Amounts | Runs | |
|---|---|---|---|---|---|
| `stage1` | the eleven arms of the first table | 3,000 | 50% | 55 | done |
| `stage1_added` | the four added arms | 3,000 | 50% | 20 | done |
| `time` | `magnitude_global`, `random`, `ticket`, `attention_qk` | 0 to 1,000 in steps of 200, then 2,000, 4,000, 5,000 | 50% | 180 | done |
| `amount` | `magnitude_global`, `random` | 3,000 | 10% to 90% in steps of 10 | 80 | done |
| `subtract` | `magnitude_global`, `magnitude_keep_qk`, `attention_qk`, `random`, `ticket`, on (a - b) mod 113 | 3,000 | 50% | 25 | done |
| `subtract_time` | `random`, on (a - b) mod 113 | 0 to 1,000 in steps of 200, then 2,000, 4,000, 5,000 | 50% | 45 | done |

The time sweep is finer early because `t_mem` is near epoch 135 and the model keeps memorizing until about epoch 1,400. It has no unpruned runs: an unpruned continuation is the baseline run itself (the notebook checks this at epoch 3,000), so each seed's baseline `t_gen` is the comparison at every prune epoch.

Each seed has one random mask: `random` uses the same one at every prune epoch, and its mask at a smaller amount lies inside its mask at a larger one. So along a sweep only the epoch or the amount changes. How much a different random mask would change a seed's result is not measured.

What we expect, written before these runs (2026-12-04):

- `magnitude_keep_qk`: the reference arm's speed-up disappears. Its mask leaves train accuracy at 0.85, against 0.09 with the `W_Q` and `W_K` part.
- `memorizer`: slower than unpruned (one pilot run: 8,970 against 8,090).
- `mlp_all`: memorizes again but does not generalize (one pilot run, 8,000 epochs).
- `attention_qk_plus_random`: no expectation.
- `time`: `ticket` works at every epoch. `random` and `magnitude_global` help only from some point in the plateau on; in single pilot runs that point was between epochs 200 and 1,400 for `random` and between 1,400 and 3,000 for `magnitude_global`, which is where its threshold starts to remove `W_Q`. `attention_qk` before epoch 1,400 is untested.
- `amount`: `magnitude_global` turns from harmful to helpful between 30% and 50%, where its threshold reaches `W_Q` and `W_K` (it removes about 40% of `W_Q` at 30% and 99% at 50%).

### A second task, to test the explanation

The explanation of the addition results is that `W_Q` and `W_K` can go because addition does not care about the order of a and b. The `subtract` stage tests it on (a - b) mod 113, where the order matters. It starts from the baseline's `subtract_seed0` to `subtract_seed4` runs: the same seeds, so the same train/test split and the same initial weights, with only the labels changed.

Five arms at the epoch and amount of Stage 1. What the explanation predicts, written before any subtraction run had finished (2026-12-05):

| Arm | On addition | Predicted on subtraction |
|---|---|---|
| `magnitude_global` | 0.47 | no speed-up. If it still halves the time to grok, the explanation is wrong |
| `magnitude_keep_qk` | 1.91 | at least as fast as the reference arm, the opposite order from addition |
| `attention_qk` | 0.26 | train accuracy stays at or below 85%, and it never groks (see below) |
| `random` | 0.54 | still faster than unpruned in most seeds. Less sure: it also removes half of `W_Q` and `W_K`, which this task needs |
| `ticket` | 0.05 | still far faster than unpruned |

For the subtraction baseline alone we predict that `W_Q` and `W_K` shrink less during training than on addition.

The `attention_qk` prediction is forced by the architecture, so it is a sanity check and not evidence. Without `W_Q` and `W_K` the model gives (a, b) and (b, a) the same output (on a checkpoint the two differ by 2e-5, with logits up to 48). On subtraction those two pairs have different labels, and 30% of the training pairs have their mirror in the training set.

The other arms, the controls and the two sweeps are not repeated on subtraction: they do not bear on this explanation.

**The subtraction baseline** (five runs, finished before the pruning runs were queued). All five seeds grok, later than on addition: `t_gen` is 15,162 to 18,550, against 8,088 to 14,172. `t_mem` is 137 to 146 and the test loss peaks at epoch 1,373 to 1,447, so epoch 3,000 is inside the plateau as it is on addition.

The prediction for the baseline was wrong. `W_Q` and `W_K` shrink as much on subtraction as on addition (mean norm over seeds):

| Epoch | 0 | 1,000 | 3,000 | 10,000 | 40,000 |
|---|---|---|---|---|---|
| `W_Q`, addition | 11.3 | 16.0 | 5.6 | 4.0 | 3.5 |
| `W_Q`, subtraction | 11.3 | 16.6 | 5.6 | 4.9 | 3.1 |
| `W_K`, addition | 11.3 | 8.5 | 5.0 | 3.8 | 3.4 |
| `W_K`, subtraction | 11.3 | 8.9 | 5.0 | 4.6 | 3.1 |

So training shrinks these two matrices whether or not the task needs them: that they shrink does not show the model can do without them. It also makes the test cleaner: at epoch 3,000 a global 50% threshold removes 99.0% of `W_Q` on subtraction and 99.5% on addition, so the reference arm applies nearly the same mask to both tasks.

**A time sweep on subtraction** (`subtract_time`, added after the `subtract` results below). Of the five arms, the random mask is the only one that brings grokking forward on both tasks, and on addition it is the arm that needs the plateau: it helps in every seed only from epoch 2,000 on. This stage asks whether that holds on subtraction too. It runs `random` at 50% at the prune epochs of `time`, on the five subtraction seeds; epoch 3,000 is in `subtract`.

What we expect, written before these runs (2026-12-05), is the shape it has on addition:

- From the init: slower than unpruned in most seeds (on addition 1.44, slower in four of five).
- Epochs 200 to 1,000: close to 1, faster in some seeds and slower in others.
- Epoch 2,000: faster in most seeds.
- Epochs 4,000 and 5,000: faster in every seed, and by more than at epoch 3,000 (0.73).

Choices that apply to every arm:

- **What can be pruned:** the nine weight matrices (`model.weight_matrices()`). Biases are left alone, except the `b_in` entries of removed neurons.
- **Held at zero** means the mask is applied again after every optimizer step. In `attention_qk_plus_random` only `W_Q` and `W_K` are held.
- **The optimizer state** is loaded from the baseline checkpoint and not touched.
- **Training settings** come from the baseline checkpoint's own config. Only the checkpoint schedule differs (every 1,000 epochs).
- **Random arms** draw from a generator seeded with 1000 + the run's seed. The run's seed itself produced the initial weights, and draws from that stream are correlated with them.

## Results at epoch 3,000 and 50%

All 75 runs of `stage1` and `stage1_added` finished. The table gives `t_gen`, the first epoch with 99% test accuracy. "Relative" is the number of epochs from the intervention to grokking, divided by the same number for that seed's unpruned run: 0.5 means half as long.

![Time to grok for every arm and seed](figures/stage1_time_to_grok.png)

| Axis | Arm | `seed0` | `seed1` | `seed2` | `seed3` | `seed4` | Relative, median (range) | Train accuracy right after |
|---|---|---|---|---|---|---|---|---|
| control | `none` | 14,172 | 10,566 | 10,397 | 10,994 | 8,088 | 1 | 1.00 |
| reference | `magnitude_global` | 9,166 | 6,419 | 6,168 | 7,548 | 5,410 | 0.47 (0.43 to 0.57) | 0.07 |
| criterion | `random` | 9,036 | 5,760 | 8,449 | 9,280 | 4,679 | 0.54 (0.33 to 0.79) | 0.02 |
| | `ticket` | 3,500 | 3,404 | 3,446 | 3,380 | 3,324 | 0.05 (0.04 to 0.06) | 0.03 |
| | `memorizer` | 18,174 | 12,760 | 12,324 | 13,306 | 8,966 | 1.29 (1.17 to 1.36) | 0.13 |
| scope | `magnitude_layer` | not by 40,000 | 28,833 | 24,689 | 26,280 | 14,969 | 2.93 (2.35 to more than 3.31) | 0.43 |
| | `magnitude_keep_qk` | 25,966 | 18,575 | 17,164 | 17,798 | 11,561 | 1.91 (1.68 to 2.06) | 0.84 |
| | `attention_qk` | 5,883 | 4,735 | 4,860 | 5,415 | 4,335 | 0.26 (0.23 to 0.30) | 0.08 |
| | `neurons` | 11,592 | 8,919 | 8,316 | 9,859 | 6,624 | 0.77 (0.71 to 0.86) | 0.26 |
| | `mlp_all` | not by 40,000 | not by 40,000 | not by 40,000 | not by 40,000 | not by 40,000 | never | 0.03 |
| after pruning | `magnitude_release` | 11,183 | 8,366 | 8,548 | 9,265 | 6,344 | 0.73 (0.66 to 0.78) | 0.07 |
| | `random_release` | 7,006 | 4,665 | 5,369 | 7,563 | 4,163 | 0.32 (0.22 to 0.57) | 0.02 |
| combined | `attention_qk_plus_random` | 4,862 | 3,693 | 4,102 | 6,104 | 3,584 | 0.15 (0.09 to 0.39) | 0.01 |
| controls | `shrink` | 12,696 | 9,201 | 9,166 | 10,033 | 7,018 | 0.83 (0.79 to 0.88) | 0.62 |
| | `noise` | 10,742 | 7,433 | 7,903 | 9,176 | 6,242 | 0.66 (0.59 to 0.77) | 0.08 |

What it shows, by axis:

- **Reference.** Pruning during the plateau does bring grokking forward: the reference arm groks in about half the remaining time, in every seed.
- **Criterion.** A random mask does about as well as the magnitude mask on average, but varies much more between seeds; it beats the reference in three of five. So weight magnitude is not what makes the reference arm work. The mask of the grokked model is far better: every seed groks 320 to 500 epochs after pruning. That mask needs the finished run, so it shows what is possible and is not a method.
- **Scope.** With one threshold per matrix, the same criterion and amount delay grokking two- to threefold in every seed; `seed0` is at 19% test accuracy at epoch 40,000. Removing only `W_Q` and `W_K`, 14.5% of the weights, is the fastest arm that uses no knowledge of the final model, and the most consistent. Removing half the MLP neurons helps a little.
- **After pruning.** Holding the zeros helps the magnitude mask and hurts the random mask, each in all five seeds.
- **Controls.** Shrinking the weights and adding noise also bring grokking forward in every seed, less than the reference arm does. A held random mask beats the noise control in only three of five seeds, so part of what pruning does is the disruption itself.

The four added arms came out as expected (the expectations are listed above, under Stages):

- **`magnitude_keep_qk`.** Without its `W_Q` and `W_K` part, the reference mask does not just lose its speed-up: it delays grokking about twofold in every seed. So the reference arm is two effects with opposite signs. Deleting `W_Q` and `W_K` alone gives 0.26, magnitude pruning of everything else alone gives 1.91, and together they give 0.47.
- **`memorizer`.** A mask chosen by a model that only memorizes delays grokking in every seed, the opposite of `ticket`.
- **`mlp_all`.** Without its MLP the model fits the training set again within 500 epochs and then never generalizes: test accuracy is 2% to 7% at epoch 40,000 in all five seeds. Of the two parts that can be removed whole, one speeds grokking up about fourfold and the other prevents it.
- **`attention_qk_plus_random`.** The two fastest arms partly add up. It is faster than `random_release` in every seed and faster than `attention_qk` in four of five, and is the fastest arm that does not use the final model. `ticket` is still about three times faster.

### Why the reference arm works

At epoch 3,000, `W_Q` and `W_K` are much smaller than the other matrices. One global threshold at 50% therefore removes 99% of `W_Q` and 91% to 93% of `W_K`, along with 53% of the two MLP matrices and about 20% of the embedding, the unembedding, `W_V` and `W_O`. Without query and key weights the attention is uniform, so the model must give (a, b) and (b, a) the same answer. That is exact for `attention_qk`. For the reference arm it is close: the few query and key weights it keeps grow again, but the model still answers every mirrored pair (table below).

About 30% of the test pairs have their mirror image in the training set. The table splits test accuracy 1,000 epochs after the intervention by that (mean over seeds, from `figures/stage1_mirrored_pairs.csv`):

| Arm | Test pairs whose mirror is in train | The other test pairs |
|---|---|---|
| `none` | 21% | 0% |
| `magnitude_global` | 100% | 3% |
| `attention_qk` | 100% | 19% |
| `magnitude_release` | 32% | 0% |
| `magnitude_layer` | 23% | 0% |
| `random` | 51% | 7% |
| `magnitude_keep_qk` | 21% | 0% |
| `attention_qk_plus_random` | 100% | 75% |

This is the shelf at 30% test accuracy that the reference arm and `attention_qk` reach within 100 epochs (`figures/stage1_curves_seed0`). It also fits the other two magnitude arms. Released, `W_Q` and `W_K` are back at their old norm within 1,000 epochs. With a threshold per matrix, only half of each is removed.

## Results: the prune epoch

The `time` stage: four arms at 50%, pruned at ten epochs (epoch 3,000 is from the table above). All 200 runs grok. The table is the median over five seeds of the time to grok relative to unpruned; the unpruned time is the same seed's baseline run from the prune epoch on.

![Time to grok against the prune epoch](figures/time_sweep.png)

| Pruned at epoch | 0 | 200 | 400 | 600 | 800 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `magnitude_global` | 1.96 | 2.04 | 2.20 | 2.17 | 1.91 | 1.82 | 1.28 | 0.47 | 0.37 | 0.38 |
| `random` | 1.44 | 1.10 | 1.15 | 0.97 | 0.95 | 0.94 | 0.68 | 0.54 | 0.53 | 0.41 |
| `ticket` | 0.07 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.05 | 0.05 | 0.06 | 0.06 |
| `attention_qk` | 0.39 | 0.35 | 0.34 | 0.34 | 0.32 | 0.31 | 0.28 | 0.26 | 0.25 | 0.27 |

The same runs as the epoch at which the median seed groks. Unpruned, that is epoch 10,566.

| Pruned at epoch | 0 | 200 | 400 | 600 | 800 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `magnitude_global` | 26,863 | 23,444 | 23,517 | 23,182 | 20,292 | 20,171 | 12,766 | 6,419 | 6,359 | 6,879 |
| `random` | 15,784 | 11,444 | 11,873 | 10,767 | 11,059 | 9,806 | 9,214 | 8,449 | 7,591 | 7,221 |
| `ticket` | 785 | 627 | 812 | 1,003 | 1,210 | 1,407 | 2,405 | 3,404 | 4,368 | 5,360 |
| `attention_qk` | 4,425 | 3,616 | 3,732 | 3,844 | 3,907 | 3,948 | 4,308 | 4,860 | 5,548 | 6,332 |

What it shows:

- **The reference arm helps only late.** Pruned at any epoch up to 2,000 it delays grokking in all five seeds, about twofold up to epoch 1,000. From epoch 3,000 on it speeds grokking up in all five. Pruning near `t_mem` (epoch 135) with the HW4 recipe makes things worse.
- **The switch is where its threshold wipes out `W_Q`.** The table below follows the reference arm. Up to epoch 1,000 its threshold removes less than half of `W_Q`. At epoch 2,000 it removes 87%, which is not enough: the model answers 41% of the mirrored test pairs and groks later than unpruned. From epoch 3,000 it removes more than 99%, the model answers every mirrored pair, and it groks sooner.
- **A random mask needs the plateau.** From the init it is slower in four of five seeds. From epoch 200 to 1,000 it is mixed (faster in two to four of five seeds, median near 1). From epoch 2,000 on it is faster in all five, and more so the later it is applied. The seeds differ a lot: 0.23 to 0.86 at epoch 5,000.
- **`ticket` works at any epoch.** Pruned at any epoch from 200 on, every seed groks 290 to 525 epochs later. From the init, which is the setting of the Grokking Tickets paper, the seeds grok at epochs 653 to 1,715.
- **`attention_qk` works at any epoch too, the init included,** in all five seeds. So this speed-up does not come from pruning during the plateau. A model that never has query and key weights groks at epochs 3,886 to 5,379, against 8,088 to 14,172 with them. In epochs, removing them early is best: the median seed groks at epoch 3,616 when pruned at epoch 200 and at 6,332 when pruned at 5,000.

| The reference arm, pruned at epoch | 0 | 200 | 400 | 600 | 800 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| share of `W_Q` removed | 50% | 46% | 39% | 34% | 32% | 35% | 87% | 99.5% | 99.9% | 100% |
| share of `W_K` removed | 50% | 66% | 73% | 79% | 84% | 87% | 93% | 92% | 91% | 90% |
| train accuracy right after | 0.01 | 0.36 | 0.37 | 0.36 | 0.32 | 0.30 | 0.21 | 0.07 | 0.06 | 0.06 |
| mirrored test pairs answered | 20% | 14% | 15% | 16% | 19% | 22% | 41% | 100% | 100% | 100% |

"Mirrored test pairs answered" is test accuracy on the pairs whose mirror image is in the training set, as in the table further up. It is measured at the first checkpoint after pruning, the next multiple of 1,000 epochs (`figures/time_mirrored_pairs.csv`). An attention score is a product of a query and a key, so removing `W_Q` alone already makes the attention uniform.

## Results: the amount pruned

The `amount` stage: the reference arm and the random mask at epoch 3,000, from 10% to 90% (50% is from the table above).

![Time to grok against the amount pruned](figures/amount_sweep.png)

| Amount pruned | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| `magnitude_global`, median relative | 1.13 | 1.20 | 1.37 | 1.17 | 0.47 | 0.42 | 0.42 | 0.33 | 1.86 |
| seeds that grok sooner than unpruned | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 4 | 1 |
| share of `W_Q` removed | 0.4% | 7% | 42% | 84% | 99.5% | 100% | 100% | 100% | 100% |
| train accuracy right after | 1.00 | 1.00 | 0.95 | 0.53 | 0.07 | 0.05 | 0.04 | 0.03 | 0.01 |
| mirrored test pairs answered at epoch 4,000 | 21% | 22% | 23% | 38% | 100% | 100% | 100% | 100% | 98% |
| `random`, median relative | 0.84 | 0.78 | 0.71 | 0.59 | 0.54 | 0.56 | 2.15 | never | never |
| seeds that grok sooner than unpruned | 5 | 5 | 4 | 5 | 5 | 3 | 0 | 0 | 0 |
| seeds that grok by epoch 40,000 | 5 | 5 | 5 | 5 | 5 | 5 | 4 | 0 | 0 |

What it shows:

- **The reference arm switches between 40% and 50%.** Up to 40% it delays grokking in all five seeds. Up to 30% it leaves the memorized solution standing (train accuracy 0.95 or more). From 50% to 80% it speeds grokking up, in all five seeds up to 70% and in four at 80%. The switch is again where its threshold goes from most of `W_Q` (84%) to nearly all of it (99.5%) and the model starts to answer every mirrored pair.
- **At 90% it delays grokking again,** in four of five seeds, although `W_Q` is gone. Removing `W_Q` is needed for the reference arm to help, but it is not enough when too little else is left. All 45 runs of this arm grok.
- **A random mask helps from 10% on,** more with more pruning up to 50% (0.84 down to 0.54). Even 10% takes train accuracy down to 0.59. At 60% two seeds are slower than unpruned, at 70% all five are, and at 80% and 90% no seed groks by epoch 40,000: each fits the training set again and stays at 3% to 22% test accuracy. The magnitude mask at 80% still groks in every seed.

## What the two sweeps add

- The course's recipe (global magnitude, held) brings grokking forward only in a window: pruned at epoch 3,000 or later, with 50% to 80% removed. Earlier or lighter, it delays grokking in every seed. (The two sweeps cross at epoch 3,000 and 50%; the rest of that window was not run.) In every setting where it helps, its threshold removes at least 99% of `W_Q`.
- Removing `W_Q` and `W_K` on purpose helps at any epoch, also before training starts. That is a property of the task (addition is commutative, so the model does not need to tell a from b), not of the plateau.
- The random mask is the arm for which the plateau matters. It helps in every seed only from epoch 2,000 on, more the later it is applied, and only up to about 60% of the weights.
- The mask of the grokked model works at any epoch.

Against what we wrote down before the runs: `ticket` at every epoch, the reference arm's switch between epochs 1,400 and 3,000, and its switch between 30% and 50% all held. For the random mask there is no single switch point: one seed is faster at every epoch, another only from epoch 2,000. The reason needed one correction: the reference arm starts to help where its threshold removes nearly all of `W_Q`, not where it starts to remove it. Three things we had not expected: `attention_qk` helps from the init, the reference arm delays grokking again at 90%, and a held random mask of 80% or more prevents grokking.

## Results: a task where the order matters

Five arms on (a - b) mod 113, pruned at epoch 3,000 with 50% removed. Time to grok relative to the same seed unpruned; "never" is not by epoch 40,000. The predictions are the ones in the design section above.

| Arm | Addition, median | Subtraction, median | Subtraction, seeds 0 to 4 | Faster than unpruned | Prediction |
|---|---|---|---|---|---|
| `magnitude_global` | 0.47 | 1.08 | 0.94, 1.69, 1.08, 1.03, 2.18 | 1 of 5 | held: no speed-up |
| `magnitude_keep_qk` | 1.91 | 2.49 | 2.91, 2.49, 1.91, 2.45, never | 0 of 5 | failed: slower than the reference arm in every seed |
| `attention_qk` | 0.26 | never | never in all five | 0 of 5 | held |
| `random` | 0.54 | 0.73 | 0.73, 0.60, 0.73, 0.62, 0.86 | 5 of 5 | held |
| `ticket` | 0.05 | never | never, never, never, never, 0.20 | 1 of 5 | failed |

![Time to grok on addition and on subtraction](figures/subtract_time_to_grok.png)

- **The reference arm loses its speed-up.** Its mask is nearly the same on both tasks: it removes 97% to 100% of `W_Q` and takes train accuracy below 0.1. On addition every seed then groks in about half the time. On subtraction one seed is slightly faster, two are slightly slower, and two take 1.7 and 2.2 times as long. This is what the explanation predicted: the speed-up on addition needs a task that lets the model treat (a, b) and (b, a) alike.
- **A handful of `W_Q` weights is enough for subtraction.** The reference mask leaves 6 to 460 of the 16,384 `W_Q` weights. All five seeds fit the training set again and grok through them.
- **`attention_qk` never groks, as it must.** Every seed ends at exactly the ceiling for a model that cannot tell a from b, which fits one of each mirrored pair in the training set: 85.1% to 85.6% train accuracy. Test accuracy ends at 26% to 29%.
- **`ticket` fails, in three seeds for that same reason.** The mask of the grokked subtraction model removes every `W_Q` weight in seeds 0, 1 and 3. Those runs end at the same ceiling as `attention_qk`. In the two seeds where it leaves some of `W_Q` (27% and 9%), seed 4 groks at epoch 5,967, in a fifth of the unpruned time, and seed 2 fits the training set but is at 96.9% test accuracy at epoch 40,000. On addition the grokked model's mask also removes all of `W_Q` in seeds 0, 1 and 3. There it does no harm.
- **`random` still helps,** in all five seeds, by less than on addition. It removes half of `W_Q` and `W_K` and that leaves enough.
- **`magnitude_keep_qk` is the slowest arm that groks.** We predicted it would beat the reference arm on this task, because it keeps `W_Q` and `W_K`. It is slower in every seed, and seed 4 does not grok (22% test accuracy at epoch 40,000). It is the reference mask without the `W_Q` and `W_K` part, so on subtraction too, removing nearly all of `W_Q` and `W_K` along with the rest is better than keeping them. Its mask leaves the memorized solution partly standing (train accuracy 0.43 to 0.71 right after), as it does on addition (0.84), where it is also slow.

**Small weights are not unused weights.** The grokked model uses its `W_Q` on both tasks. With `W_Q` set to zero, the epoch-40,000 baseline model falls from 100% test accuracy to 4% to 30% on addition and to 1% on subtraction. Yet one global magnitude threshold at 50% puts all of `W_Q` below the cut in three of five seeds on each task, because weight decay shrinks `W_Q` and `W_K` on both tasks alike. On addition a model that loses `W_Q` can learn another solution that ignores the order (`attention_qk` groks in every seed). On subtraction there is no such solution.

What this changes about the addition results:

- The three fastest arms on addition (`ticket`, `attention_qk`, the reference arm) all remove all or nearly all of `W_Q`. Part of each of those speed-ups is specific to a task that ignores the order. `ticket` is still five times faster than `attention_qk` on addition, so the rest of its mask matters as well.
- The explanation was incomplete. It said removing `W_Q` and `W_K` helps because of commutativity. On subtraction the reference arm is still faster than `magnitude_keep_qk` in every seed, so removing them does something else as well. One reading, not tested: a magnitude mask that leaves memorization standing delays grokking, and the `W_Q` and `W_K` part of the mask is what breaks the memorization.
- Of the five arms, the random mask is the only one whose speed-up carried over.

### The random mask at other prune epochs, on both tasks

The `subtract_time` stage: `random` at 50% on subtraction at the prune epochs of the addition sweep. Median time to grok relative to unpruned, and how many of the five seeds are faster than unpruned:

| Pruned at epoch | 0 | 200 | 400 | 600 | 800 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Addition, median | 1.44 | 1.10 | 1.15 | 0.97 | 0.95 | 0.94 | 0.68 | 0.54 | 0.53 | 0.41 |
| Addition, seeds faster | 1 | 2 | 2 | 3 | 3 | 4 | 5 | 5 | 5 | 5 |
| Subtraction, median | never | 1.22 | 1.09 | 1.35 | 1.34 | 1.03 | 0.80 | 0.73 | 0.68 | 0.62 |
| Subtraction, seeds faster | 0 | 1 | 1 | 0 | 1 | 2 | 5 | 5 | 5 | 5 |

![The random mask against the prune epoch, on addition and on subtraction](figures/subtract_time_sweep.png)

- **The switch is at the same place on both tasks.** The random mask is faster than unpruned in every seed from epoch 2,000 on. Up to epoch 1,000 it is faster in at most two seeds of five on subtraction. On both tasks the test loss peaks near epoch 1,400, between the two.
- **Before the switch it hurts more on subtraction.** From epoch 200 to 1,000 the median is 1.03 to 1.35, against 0.94 to 1.15 on addition. From the init, four of five seeds do not grok by epoch 40,000: they fit the training set by epoch 275 and end at 0.2% to 17% test accuracy. The fifth groks at epoch 37,912. On addition all five grok from the init.
- **Later is better, by less than on addition.** From epoch 2,000 to 5,000 the median goes from 0.80 to 0.62 (on addition from 0.68 to 0.41). It does not hold in every seed: seed 2 is fastest when pruned at epoch 2,000.

Against the predictions: the ones for the init and for epochs 2,000, 4,000 and 5,000 held. For epochs 200 to 1,000 we predicted "close to 1"; it is slower than that, up to 1.35 at the median.

## Limits

- The time sweep is at 50% only and the amount sweep at epoch 3,000 only. Four arms have a time sweep and two an amount sweep; the other arms were run at one epoch and one amount.
- The time sweep stops at epoch 5,000. The baseline seeds grok between epochs 8,088 and 14,172 on addition and between 15,162 and 18,550 on subtraction, so the later part of the plateau is not covered.
- Five seeds. "In every seed" is the only test used. Each seed has one random mask, so the spread of the random arms mixes the seed and the mask.
- On subtraction, five arms were run at epoch 3,000 and 50%, and only the random mask has a time sweep. The amount sweep, the controls and the other arms were not repeated.
- The `ticket` result on subtraction is for one global threshold at 50%. A mask of the grokked model with one threshold per matrix, which would keep half of `W_Q`, was not tried.
- Both tasks are modular arithmetic on the same model.
- Three of the 318 addition runs that grok, none with held zeros (`seed0` `shrink`, `seed1` `magnitude_release`, `seed3` `random_release`, all at epoch 3,000), have short drops in train and test accuracy long after grokking, to about 0.7 for 5 to 30 epochs, and recover. A fourth (`seed3` `random` at epoch 5,000) dips to 0.90 for one epoch. No baseline run and no subtraction run has one. `t_gen` is not affected.

Checks (section 7 of the notebook): each seed's `none` run is identical to its baseline run in every row of `metrics.csv`, and at epoch 40,000 every held run of all 405 has exactly the zeros recorded in its `intervention.json`.

## If time allows

Two ways to prune that the course teaches and this experiment has not tried. We set them aside on 2026-12-05 and may return to them if time allows.

- **Iterative pruning** (Lecture 14; HW4 Lab 2d and 2e). Every arm here prunes once. Iterative pruning raises the sparsity step by step while training continues. It would test the claim that pruning helps when it breaks the memorized solution at once: a schedule built to keep accuracy should then not help. If it does help, that claim is wrong.
- **Saliency** (Lecture 17: weight times gradient; Lecture 16: Optimal Brain Damage). It ranks weights by how much the loss would change without them, not by their size. On subtraction a magnitude threshold removes `W_Q` although the model needs it, and saliency is the course's answer to that. To check first, without training: the train loss in the plateau is about 3e-7, so the gradients are near zero and the ranking may be noise.

Both would be new arms at epoch 3,000 and 50% on both tasks, about 40 runs.

Other methods from the lectures belong elsewhere: L1 penalties and soft thresholding in the second question of this folder (see "Not built" below), low-rank truncation in `measure/`.

## Running it

Needs the baseline's checkpoints in `baseline/runs/`.

Open `in_the_plateau.ipynb` with the `661project` kernel: Setup, Launch, Monitor, Analyze, as in the baseline notebook. Launch submits one Slurm job array, one task per run on its own RTX 2080 Ti.

To run one run directly:

```bash
python intervene/train.py smoke                          # 300 epochs after pruning
python intervene/train.py seed0_e3000_random_s50         # to epoch 40,000
```

A run name is `seed<seed>_e<prune epoch>_<arm>_s<percent pruned>`; `none`, `attention_qk` and `mlp_all` have no amount and so no `_s` part. Subtraction runs start with `subtract_`, like the baseline runs they load.

## What a run writes

Each run writes to `runs/<run_name>/` the same files as a baseline run (see the top-level README), starting at the prune epoch, plus:

| File | Content |
|---|---|
| `intervention.json` | the run's settings; train accuracy, test accuracy and weight norm right before and right after the intervention; the fraction of each matrix that was pruned |

The first row of `metrics.csv` is the prune epoch, measured after the intervention. In `summary.json`, `t_mem` is the first epoch at which train accuracy is back at 99%.

## Files

| File | Content |
|---|---|
| `runs.yaml` | the stages: seeds, arms, prune epochs and sparsities |
| `interventions.py` | reads `runs.yaml`; builds the masks; applies each arm |
| `train.py` | runs one run |
| `in_the_plateau.ipynb` | launch, monitor, analyze |
| `figures/stage1_time_to_grok` | every arm and seed: time to grok relative to unpruned, and train accuracy right after the intervention |
| `figures/stage1_curves_seed0` | test accuracy after the intervention for seed 0, one panel per axis |
| `figures/stage1_table.csv`, `stage1_runs.csv` | the table above, and one row per run |
| `figures/stage1_mirrored_pairs.csv` | test accuracy split by whether the mirrored pair is in the training set |
| `figures/time_sweep`, `figures/amount_sweep` | time to grok relative to unpruned against the prune epoch and against the amount pruned, one panel per arm |
| `figures/time_table.csv`, `amount_table.csv` | the medians behind those figures |
| `figures/time_mirrored_pairs.csv`, `amount_mirrored_pairs.csv` | mirrored test pairs answered at the first checkpoint after pruning |
| `figures/sweep_runs.csv` | one row per addition run, all 335 |
| `figures/subtract_time_to_grok` | the five arms on addition and on subtraction: time to grok relative to unpruned |
| `figures/subtract_table.csv`, `subtract_runs.csv` | the five arms on both tasks, and one row per subtraction run |
| `figures/subtract_time_sweep` | the random mask on both tasks: time to grok relative to unpruned against the prune epoch |
| `figures/subtract_time_table.csv`, `subtract_time_runs.csv` | the medians behind that figure, and one row per subtraction run of the random mask |
| `figures/subtract_by_seed.csv` | subtraction by seed: the train accuracy a model without `W_Q` can reach, where `attention_qk` and `ticket` ended, and the `W_Q` weights the reference mask leaves |

## Compression in place of weight decay (Q4)

A stretch goal, formerly the `replace_weight_decay/` folder. Without weight decay the baseline never groks: its five `no_wd` seeds stay at 1% to 7% test accuracy. Weight decay is one kind of pressure to compress. The question: does a different kind, pruning, make the model grok in its place?

Of the methods the proposal and slide 25 list (pruning in steps, quantization-aware training, forcing low rank, the proximal step of an L1 penalty), this tries **pruning in steps**, the one the proposal names ("replace weight decay with proximal updates such as iterative pruning") and the one closest to the arms above.

### Design

It is the same kind of run as the ones above: load a baseline checkpoint, here epoch 0 (the init), and keep training. Two things change: weight decay is set to 0, and the model is pruned step by step during training instead of once.

- **Schedule.** The share of weights removed rises from 0 at epoch 0 to its final amount at epoch 10,000, about when the baseline groks with weight decay (mean `t_gen` 10,843), and then stays there to epoch 40,000. It rises in a step every 100 epochs, fast at first and slowly at the end: the cubic schedule of Zhu and Gupta (2017), with sparsity at epoch t equal to s × (1 − (1 − t / 10,000)³). That puts 27% of the final amount in place by epoch 1,000 and 88% by epoch 5,000.
- **Held.** A pruned weight is set to zero again after every update and never comes back, as in the held arms above. Each step's mask lies inside the one before.
- **Run names** end in `_wd0`, e.g. `seed0_e0_iterative_magnitude_s90_wd0`.

| Arm | Which weights each step removes | Differs from the reference by |
|---|---|---|
| `iterative_magnitude` | the smallest by magnitude, one threshold for all nine matrices | reference: the recipe of `magnitude_global`, applied in steps |
| `iterative_random` | a random order fixed in advance, the same share of every matrix | criterion, as `random` above |
| `none` | nothing | control: weight decay 0 and nothing else; on addition it is the baseline's `no_wd` run again |

| Stage | Task | Arms | Final amounts | Runs |
|---|---|---|---|---|
| `without_wd` | (a + b) mod 113 | the three above | 50%, 90% | 25 |
| `without_wd_subtract` | (a − b) mod 113 | the three above | 50%, 90% | 25 |

Five seeds each. The weight-decay baseline of the same seed (`seed<n>`, `subtract_seed<n>`) is the run that groks, and `none` is the run that does not. A run counts as grokking if its test accuracy reaches 99% by epoch 40,000.

### What we expect, written before these runs (2026-12-06)

No pilot run was made beyond a 1,000-epoch smoke test, so these are guesses from the results above.

1. `none` on addition is identical to `no_wd_seed<n>` in every row of `metrics.csv`, as `none` at epoch 3,000 was to the baseline.
2. `none` on subtraction memorizes and never groks: test accuracy stays below 10% in all five seeds.
3. `iterative_random` groks in no seed at either amount on either task. A random mask makes the network smaller but gives it no reason to prefer the general solution, and without weight decay nothing else does.
4. `iterative_magnitude` at 50% groks in no seed on either task.
5. `iterative_magnitude` at 90% is the open one. On addition its final test accuracy is above `none` in all five seeds, but it reaches 99% in fewer than three. On subtraction it groks in no seed.
6. The global threshold removes a larger share of `W_Q` and `W_K` than of the network as a whole, on both tasks, as it did at epoch 3,000. Without weight decay the gap is smaller than the 99% / 92% against 50% seen there.

### Results

**The answer, in short.** No. Pruning in steps does not replace weight decay: none of the 50 runs groks, on either task, at either amount. Pruning without weight decay does not even shrink the model: the weights that survive grow, and the weight norm of every pruning arm ends above the run that prunes nothing (78 to 111 against 74 to 75), where weight decay takes it down to about 30. One arm moves test accuracy: a random mask at 90% on addition ends at 36% to 41% in every seed. Most of that is the shortcut of section "Why the reference arm works": the model answers (a, b) like (b, a).

| Task | Arm | Grokked | Final test accuracy (mean) | Final weight norm (mean) |
|---|---|---|---|---|
| addition | `none` | 0 of 5 | 0.038 | 74.2 |
| | `iterative_magnitude` 50% | 0 of 5 | 0.042 | 77.5 |
| | `iterative_magnitude` 90% | 0 of 5 | 0.105 | 89.7 |
| | `iterative_random` 50% | 0 of 5 | 0.088 | 83.6 |
| | `iterative_random` 90% | 0 of 5 | 0.383 | 99.9 |
| subtraction | `none` | 0 of 5 | 0.001 | 75.0 |
| | `iterative_magnitude` 50% | 0 of 5 | 0.002 | 78.4 |
| | `iterative_magnitude` 90% | 0 of 5 | 0.007 | 92.2 |
| | `iterative_random` 50% | 0 of 5 | 0.004 | 85.0 |
| | `iterative_random` 90% | 0 of 5 | 0.025 | 110.8 |

The same seeds with weight decay grok between epochs 8,088 and 14,172 on addition and 15,162 and 18,550 on subtraction. Every run memorizes, by epoch 124 to 150.

**Why random 90% reaches 38% on addition.** About 30% of the test pairs have their mirror (b, a) in the training set. At epoch 40,000 the `iterative_random` 90% runs answer 100% of those correctly in all five seeds, and 8% to 16% of the rest (chance: 0.9%). `iterative_magnitude` 90% gets 15% to 60% of the mirrored pairs and at most 1.3% of the rest; `none` gets 3% to 23% and 0% of the rest. So the random mask makes the model treat a and b alike, which is right for addition, and beyond that generalizes a little. On subtraction the same shortcut is wrong, and the arm stays below 4%.

**What the global threshold removes.** Without weight decay it still removes more of `W_K` than of anything else, and more of `W_Q` than the average, but far less one-sidedly than with weight decay at epoch 3,000 (99% and 92% at 50%):

| Task, final amount | `W_Q` | `W_K` | MLP in / out | embed | unembed |
|---|---|---|---|---|---|
| addition, 50% | 58% | 68% | 53% / 52% | 37% | 40% |
| addition, 90% | 91% | 98% | 93% / 94% | 79% | 80% |
| subtraction, 50% | 56% | 67% | 53% / 53% | 37% | 40% |
| subtraction, 90% | 89% | 98% | 93% / 94% | 79% | 80% |

**The predictions.** Five of six held in full.

1. Held: on addition, `none` is identical to `no_wd_seed<n>` in every row of `metrics.csv` (section 4 of the notebook).
2. Held: `none` on subtraction never passes 0.9% test accuracy.
3. Held as stated (no grokking), but we did not expect `iterative_random` 90% to reach 38% on addition.
4. Held.
5. Held: `iterative_magnitude` 90% ends above `none` in all five addition seeds (0.05 to 0.18 against 0.01 to 0.07), groks in none, and groks in no subtraction seed.
6. Held except in one cell: at 90% on subtraction the threshold removes 89% of `W_Q`, slightly less than the 90% average. `W_K` is above average everywhere.

**What it means.** Removing weights is not the same pressure as shrinking them. With weight decay every weight is pulled toward zero, the norm falls, and the model groks. With pruning the surviving weights are free, they grow to make up for the lost ones, and the memorized solution survives in a smaller network. In the Stage 1 runs above, pruning sped grokking up with weight decay still on; here, with nothing else pulling the weights down, it is not enough on its own.

**Limits.** One schedule (cubic, 10,000 epochs, a step every 100) and two amounts. One kind of compression: soft thresholding (the proximal step of an L1 penalty), quantization-aware training and forcing low rank were not tried, and soft thresholding shrinks every weight as weight decay does, so it may behave differently. Five seeds, one model, two tasks.

Figures: `figures/without_wd_test_accuracy` (every run, next to the same seed with weight decay), `figures/without_wd_weight_norm` (seed 0). Tables: `figures/without_wd_table.csv`, `without_wd_runs.csv`, `without_wd_removed_by_matrix.csv`.

### Other steps in place of weight decay

Pruning failed, so Mason ran a pilot on seed 0, addition only (2026-12-07, `/usr/project/xtmp/yw628/tmp/q4-pilot/`), of the other compression steps on the roadmap. Three grokked with weight decay 0: quantization-aware training at 2 bits (epoch 6,624), soft low rank at strength 3 (8,677) and at 1 (34,867), and L1 at 0.3 (33,465). These stages run every setting of that pilot on five seeds and both tasks, with the pilot's hooks unchanged (`compression_step()` in `interventions.py`), from the same init and with weight decay 0. One pilot run is one seed, so these are what we report.

| Arm | After every update | Strengths (the `sparsity` field) |
|---|---|---|
| `l1` | every weight moves lr × s toward zero, stopping at zero: the proximal step of an L1 penalty | 0.01, 0.03, 0.1, 0.3 |
| `nuclear` (soft low rank) | every singular value of each matrix moves lr × s toward zero, stopping at zero | 0.1, 0.3, 1, 3 |
| `rank` (hard low rank) | each matrix keeps only its largest singular values; the share dropped rises to s on the pruning ramp | 0.5, 0.9 |
| `qat` | the forward pass sees each matrix rounded to 2^s evenly spaced values between its min and max (the quantizer of `measure/`); a full-precision copy takes the updates | 2, 3, 4 bits |
| `iterative_magnitude`, `iterative_random` | as above, at the pilot's larger amounts | 95%, 99% |
| `l1_keep_pos`, `nuclear_keep_pos` | as `l1` and `nuclear`, with the position embedding left alone | `l1` 0.3; `nuclear` 1, 3 |

The `_keep_pos` arms are new. In the pilot, soft low rank at 3 zeroed the position embedding, the only matrix that tells a from b, which addition can do without and subtraction cannot. In `measure/`, low rank with the position embedding left alone was ahead of test accuracy in every seed of both tasks.

How the strengths compare with weight decay 1.0 (from the pilot): it moves a typical starting weight (about 0.07) by 7e-5 per update, the same pull as L1 at s = 0.07; a typical starting singular value is about 1, where soft low rank at s = 1 pulls as hard. Nothing was tuned.

| Stage | Task | Runs |
|---|---|---|
| `steps_first` | addition: `qat` 2, 3; `nuclear` 1, 3; `l1` 0.3; `nuclear_keep_pos` 1, 3; `l1_keep_pos` 0.3 | 40 |
| `steps_first_subtract` | the same on subtraction | 40 |
| `steps_rest` | addition: the pilot's other settings | 60 |
| `steps_rest_subtract` | the same on subtraction | 60 |

`check_steps.py` tests each step once on the init. Run names put the strength after the arm, e.g. `seed0_e0_qat_2_wd0`, `subtract_seed3_e0_nuclear_keep_pos_3_wd0`.

**Counting grokking.** As everywhere else: the first epoch with test accuracy at least 99%. 2-bit QAT in the pilot crossed 99% and then hovered just around it (never below 96.8%), so the tables also give the final and the best test accuracy.

#### What we expect, written before these runs (2026-12-07)

Written after seeing Mason's seed-0 pilot, so the addition predictions for these settings are partly informed by it.

1. The seed-0 addition runs repeat the pilot: the same `t_gen` (or none) for every setting.
2. On addition, `qat` 2 bits, `nuclear` 3 and `nuclear_keep_pos` 3 grok in at least 4 of 5 seeds, and their median `t_gen` is below that of the same seeds with weight decay.
3. On addition, `nuclear` 1 and `l1` 0.3 grok in at least 3 of 5 seeds, and later than with weight decay.
4. On subtraction, `nuclear` 3 groks in no seed (it zeroes the position embedding); `nuclear_keep_pos` 3 groks in at least 3 of 5.
5. On subtraction, `qat` 2 bits groks in at least 3 of 5 seeds.
6. Every setting that did not grok in the pilot (`l1` ≤ 0.1, `nuclear` ≤ 0.3, `rank`, `qat` 4, pruning at 95% and 99%) groks in no seed on either task.
7. `qat` 3 bits groks in at most 2 of 5 seeds on addition.
8. Pruning at 99% cannot fit the training set: final train accuracy below 50% in every seed, both arms, both tasks.

#### Results

**The answer, in short.** Yes, but not with pruning. Two steps replace weight decay on both tasks, in all five seeds, and grok sooner than weight decay does: **quantization-aware training at 2 bits** (median 0.47 of the weight-decay time on addition, 0.34 on subtraction) and **soft low rank at strength 3** (0.64 and 0.63; with the position embedding left alone, 0.71 and 0.54). Weaker pulls of the same kind grok later than weight decay, or only in some seeds: soft low rank at 1 and L1 at 0.3. Nothing that cuts the model and leaves the rest free groks: pruning at any amount, hard low rank. 200 runs, five seeds, two tasks; the seed-0 addition run of every setting repeats Mason's pilot exactly (`t_gen` and final test accuracy, section 5 of the notebook).

| Setting | Addition: grokked | median `t_gen` / with weight decay | Subtraction: grokked | median `t_gen` / with weight decay |
|---|---|---|---|---|
| **`qat` 2 bits** | **5 of 5** | **0.47** | **5 of 5** | **0.34** |
| **`nuclear` 3** | **5 of 5** | **0.64** | **5 of 5** | **0.63** |
| **`nuclear_keep_pos` 3** | **5 of 5** | **0.71** | **5 of 5** | **0.54** |
| `nuclear` 1 | 5 of 5 | 2.71 | 2 of 5 | never (median) |
| `nuclear_keep_pos` 1 | 5 of 5 | 2.21 | 4 of 5 | 2.12 |
| `l1` 0.3 | 4 of 5 | 2.36 | 2 of 5 | never |
| `l1_keep_pos` 0.3 | 5 of 5 | 2.66 | 2 of 5 | never |
| `qat` 3 bits | 0 of 5 (final test 22% to 93%) | | 0 of 5 (50% to 92%) | |
| `rank` 90% | 0 of 5 (final test 66% to 93%) | | 0 of 5 (4% to 21%) | |
| `l1` ≤ 0.1, `nuclear` ≤ 0.3, `rank` 50%, `qat` 4 bits | 0 of 5 each | | 0 of 5 each | |
| pruning, either arm, 50% to 99% | 0 of 5 each | | 0 of 5 each | |

With weight decay the same seeds grok at epochs 8,088 to 14,172 on addition and 15,162 to 18,550 on subtraction. The full table, with final, best and no-mirror test accuracy and weight norm for every setting, is `figures/q4_table.csv`; every seed is in `figures/q4_every_setting` (the overview) and `figures/q4_first_test_accuracy` (curves of the settings that grokked in the pilot).

**What works: a pull on every weight, every update, strong enough.** Soft low rank and L1 act like weight decay: they pull everything toward zero all the time, and what the task needs is kept by the gradient. Each has a threshold (soft low rank between 0.3 and 1, L1 between 0.1 and 0.3), and above it stronger is sooner: soft low rank at 3 groks about four times sooner than at 1. Near the threshold, subtraction is less reliable than addition.

**2-bit QAT works without small weights.** It is the fastest on both tasks, while its weight norm ends at 179 to 208, against 74 with nothing and about 30 with weight decay. Limiting how precisely each weight can be stored is enough; shrinking is not needed. One bit more and it no longer groks (3 bits: 22% to 93% on addition, 50% to 92% on subtraction), and 4 bits does nothing. 2-bit QAT on addition crosses 99% and then hovers around it (final 97% to 99%); its `t_gen` is the first crossing, as everywhere else.

**What does not work: cutting the model and leaving the rest free.** Pruning at 95% and 99% fails like 50% and 90% did; at 99% the model cannot even fit the training set (final train accuracy 2% to 13% in every seed). Hard low rank at 90% is the closest: 85% mean final test accuracy on addition, and 79% on the test pairs whose mirror is not in the training set, so it is real generalization, not only the mirror shortcut. But no seed reaches 99%.

**Soft low rank keeps what the task needs.** In the pilot, soft low rank at 3 zeroed the position embedding and `W_K`, and we predicted it would therefore fail on subtraction. It did not: on subtraction the position embedding ends at rank 1 and `W_K` at rank 2 to 4 in every seed, while on addition both go to zero in three of five seeds. The pull removes what the gradient does not hold up, and subtraction holds up the part that tells a from b. Pruning, by contrast, removes on a fixed schedule whatever the task needs. On subtraction that run pays for a tiny position embedding (norm about 0.5) with one very large direction in `W_Q` (norm 170 to 755, rank 1); our reading is that it scales the query up to keep attention sensitive to position. With the position embedding left alone this does not happen (weight norm 38).

**The predictions.** Seven of eight held in full.

1. Held: every setting's seed-0 addition run repeats the pilot exactly.
2. Held: `qat` 2 bits, `nuclear` 3 and `nuclear_keep_pos` 3 grok in 5 of 5 addition seeds, at 0.47, 0.64 and 0.71 of the weight-decay time.
3. Held: `nuclear` 1 (5 of 5) and `l1` 0.3 (4 of 5) grok on addition, later than weight decay (2.71, 2.36).
4. Half wrong: `nuclear` 3 groks in **5 of 5** subtraction seeds, not none (see above). `nuclear_keep_pos` 3 groks in 5 of 5, as predicted.
5. Held: `qat` 2 bits groks in 5 of 5 subtraction seeds.
6. Held: no setting that failed in the pilot groks in any seed on either task.
7. Held: `qat` 3 bits groks in no addition seed.
8. Held: pruning at 99% ends with train accuracy of 2% to 13% in every seed.

**Limits.** One model, two tasks, five seeds. One learning rate and one length (40,000 epochs): the late groks of soft low rank at 1 and L1 at 0.3 (epochs 17,000 to 39,000) are near the end of training, and "never" for some of their seeds may only mean "not yet". The strengths were set once from the size of the weights at init, not tuned; a setting between 3 and 4 bits, or between L1 0.1 and 0.3, was not tried. The `W_Q` reading above is an interpretation, not a test.

### Running it

In `without_weight_decay.ipynb`: Setup, Launch, Monitor, Analyze, as in `in_the_plateau.ipynb`. To run one directly:

```bash
python intervene/train.py smoke_without_wd                       # 1,000 epochs, under a minute
python intervene/train.py seed0_e0_iterative_magnitude_s90_wd0   # to epoch 40,000, about 7 minutes
```

Besides the usual files, each iterative run writes `pruning.csv`: one row per pruning step with the epoch, the target amount and the share of each matrix removed so far. Its last row is what the run holds at zero from epoch 10,000 on.
