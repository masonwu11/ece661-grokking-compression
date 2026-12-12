"""Which weights a pruning step keeps. Used by intervene/ and measure/."""

import torch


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
