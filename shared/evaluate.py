"""Loss and accuracy of a model on a data split."""

import torch
import torch.nn.functional as F


def loss_and_accuracy(logits, labels):
    """Cross-entropy loss and accuracy, both as 0-dim float64 tensors.

    The logits are cast to float64 first. In float32, log_softmax underflows
    once the model is very confident, which shows up as loss spikes late in
    training. The model itself stays float32.
    """
    loss = F.cross_entropy(logits.double(), labels)
    accuracy = (logits.argmax(dim=-1) == labels).double().mean()
    return loss, accuracy


@torch.no_grad()
def evaluate(model, split):
    """Loss and accuracy as Python floats, e.g. evaluate(model, data.test)."""
    tokens, labels = split
    loss, accuracy = loss_and_accuracy(model(tokens), labels)
    return loss.item(), accuracy.item()
