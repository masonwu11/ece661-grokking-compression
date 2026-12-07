"""Three ways to compress the model's weight matrices. Nothing is trained.

    prune           set the smallest weights to zero            HW4 Lab 2(b) and 2(e)
    quantize        round every weight to one of 2**bits values HW4 Lab 3(a), Lecture 18
    truncate_rank   drop the smallest singular values           Lecture 16

Each function takes {matrix name: matrix} and returns new matrices. The input is left alone.
"""

import torch

from shared.prune import keep_largest


def prune(weights, share, per_matrix):
    """Set the `share` of weights with the smallest magnitude to zero.

    per_matrix: every matrix loses that share (HW4 Lab 2b). Otherwise one
    threshold is shared by all matrices (Lab 2e), so some lose more than others.
    """
    magnitudes = {name: weight.abs() for name, weight in weights.items()}
    masks = keep_largest(magnitudes, share, per_matrix)
    return {name: weight * masks[name] for name, weight in weights.items()}


def quantize(weights, bits):
    """Round every weight to one of 2**bits evenly spaced values between its matrix's min and max.

    This is the linear quantizer with dynamic scaling of HW4 Lab 3(a) (Lecture 18, page 9).
    """
    n_steps = 2 ** bits - 1                                     # the gaps between 2**bits values
    quantized = {}
    for name, weight in weights.items():
        low, high = weight.min(), weight.max()
        position = (weight - low) / (high - low)                # every weight as a number in [0, 1]
        quantized[name] = torch.round(position * n_steps) / n_steps * (high - low) + low
    return quantized


def truncate_rank(weights, share, skip=()):
    """Drop the smallest `share` of each matrix's singular values (truncated SVD, Lecture 16).

    skip: names of matrices to leave as they are.
    """
    truncated = {}
    for name, weight in weights.items():
        if name in skip:
            truncated[name] = weight
            continue
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)    # weight = U @ diag(S) @ Vh, largest S first
        n_kept = len(S) - int(share * len(S))
        truncated[name] = (U[:, :n_kept] * S[:n_kept]) @ Vh[:n_kept]
    return truncated
