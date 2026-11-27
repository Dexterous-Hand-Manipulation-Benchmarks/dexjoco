"""Small helpers shared by the tests; no mujoco."""

from typing import cast

import torch


def listed(tensor: torch.Tensor) -> list[float]:
    return cast(list[float], tensor.tolist())  # pyright: ignore[reportUnknownMemberType]
