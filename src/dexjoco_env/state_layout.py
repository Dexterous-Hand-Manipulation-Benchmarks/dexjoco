"""Upstream's 80-dim policy state ("grouped80_v1", evaluation/runtime.py slots() and masks() at 47f2c99). Numpy only.

Sides are indices in the order of `ActionLayout.sides`: right (0) first, then left (1).
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

STATE_DIM = 80
RIGHT_SIDE = 0
TCP_SLOT = 7  # position (3) and quaternion w, x, y, z (4)
HAND_START = 14  # both TCP slots come first
HAND_STRIDE = 32  # room for one hand per side


def tcp_start(side: int) -> int:
    return side * TCP_SLOT


def hand_start(side: int) -> int:
    return HAND_START + side * HAND_STRIDE


def state_mask(hand_joint_counts: Sequence[int]) -> NDArray[np.bool_]:
    """Which of the 80 state entries are used when each side's hand state is its raw joint positions."""
    mask = np.zeros(STATE_DIM, dtype=np.bool_)
    for side, count in enumerate(hand_joint_counts):
        mask[tcp_start(side) : tcp_start(side) + TCP_SLOT] = True
        mask[hand_start(side) : hand_start(side) + count] = True
    return mask
