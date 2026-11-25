"""Agent action in [-1, 1] to upstream's native action (TCP deltas and absolute hand targets)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dexjoco_bench.spec import ACTION_LIMIT, TCP_DELTA_DIMS, ActionLayout, SideActionLayout


def to_native_side(layout: ActionLayout, side: SideActionLayout, action: ArrayLike) -> NDArray[np.float64]:
    """One side's upstream action: TCP deltas scaled linearly, hand targets affine on each side of home.

    Rescaled and clipped in float64 so that upstream's bound checks (tolerance 1e-9) cannot fire.
    """
    unit = np.clip(np.asarray(action, dtype=np.float64), -ACTION_LIMIT, ACTION_LIMIT)
    if unit.shape != (side.dim,):
        raise ValueError(f"The {side.side} action has shape {unit.shape}, expected ({side.dim},).")
    tcp: NDArray[np.float64] = unit[:TCP_DELTA_DIMS] * np.r_[[layout.max_translation] * 3, [layout.max_rotation] * 3]
    hand_unit = unit[TCP_DELTA_DIMS:]
    offset: NDArray[np.float64] = np.where(hand_unit >= 0.0, hand_unit * side.gain_up, hand_unit * side.gain_down)
    hand: NDArray[np.float64] = np.clip(
        np.asarray(side.home) + offset, np.asarray(side.ctrl_low), np.asarray(side.ctrl_high)
    )
    return np.concatenate([tcp, hand])


def to_native(layout: ActionLayout, action: ArrayLike) -> dict[str, NDArray[np.float64]]:
    """The upstream action of every side, from the flat agent action."""
    flat = np.asarray(action, dtype=np.float64)
    if flat.shape != (layout.dim,):
        raise ValueError(f"The action has shape {flat.shape}, expected ({layout.dim},).")
    native: dict[str, NDArray[np.float64]] = {}
    start = 0
    for side in layout.sides:
        native[side.side] = to_native_side(layout, side, flat[start : start + side.dim])
        start += side.dim
    return native
