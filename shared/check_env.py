"""Print what this environment has and run a small computation on the device.

    python -m shared.check_env
"""

import sys

import torch

from shared.device import get_device


def check_env():
    device = get_device()
    print("python :", sys.version.split()[0])
    print("torch  :", torch.__version__)
    print("device :", device)
    if device.type == "cuda":
        print("gpu    :", torch.cuda.get_device_name(0))

    # A real computation, because an unsupported GPU only fails once it is used.
    a = torch.randn(1000, 1000, device=device)
    product = a @ a
    print("matmul : ok,", tuple(product.shape))


if __name__ == "__main__":
    check_env()
