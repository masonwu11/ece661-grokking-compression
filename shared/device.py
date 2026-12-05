"""Which device to run on."""

import torch


def get_device():
    """The GPU if there is one, otherwise the CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
