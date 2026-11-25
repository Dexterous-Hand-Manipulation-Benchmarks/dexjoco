"""Agent action in [-1, 1] to upstream's native action (TCP deltas and absolute hand targets)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dexjoco_bench.simulation import NativeAction
from dexjoco_bench.spec import (
    ACTION_LIMIT,
    TCP_DELTA_DIMS,
    TCP_ROTATION_DIMS,
    TCP_TRANSLATION_DIMS,
    ActionLayout,
    SideActionLayout,
)


def to_native_side(layout: ActionLayout, side: SideActionLayout, action: ArrayLike) -> NDArray[np.float64]:
    """One side's upstream action: TCP deltas and hand targets, both linear in the action.

    A hand target is the point of the actuator's control range at fraction (a + 1) / 2: -1 is the lower limit, +1 the
    upper one, whatever the home posture.

    Rescaled and clipped in float64 so that upstream's bound checks (tolerance 1e-9) cannot fire.
    """
    unit = np.clip(np.asarray(action, dtype=np.float64), -ACTION_LIMIT, ACTION_LIMIT)
    if unit.shape != (side.dim,):
        raise ValueError(f"The {side.side} action has shape {unit.shape}, expected ({side.dim},).")
    tcp: NDArray[np.float64] = (
        unit[:TCP_DELTA_DIMS]
        * np.r_[[layout.max_translation] * TCP_TRANSLATION_DIMS, [layout.max_rotation] * TCP_ROTATION_DIMS]
    )
    hand_unit = unit[TCP_DELTA_DIMS:]
    fraction = (hand_unit + 1.0) / 2.0
    hand: NDArray[np.float64] = np.asarray(side.ctrl_low) * (1.0 - fraction) + np.asarray(side.ctrl_high) * fraction
    return np.concatenate([tcp, hand])


def from_native_hand(side: SideActionLayout, target: NDArray[np.float64]) -> NDArray[np.float64]:
    """The agent action that `to_native_side` maps to this hand target, e.g. for a scripted policy holding home."""
    low, high = np.asarray(side.ctrl_low), np.asarray(side.ctrl_high)
    inverse: NDArray[np.float64] = 2.0 * (target - low) / (high - low) - 1.0
    return inverse


def home_action(layout: ActionLayout) -> NDArray[np.float32]:
    """The scripted floor policy: no TCP motion and every hand held at its home posture, as an agent action."""
    sides = [np.r_[np.zeros(TCP_DELTA_DIMS), from_native_hand(side, np.asarray(side.home))] for side in layout.sides]
    return np.concatenate(sides).astype(np.float32)


def to_native(layout: ActionLayout, action: ArrayLike) -> NativeAction:
    """The upstream action of every side, from the flat agent action."""
    flat = np.asarray(action, dtype=np.float64)
    if flat.shape != (layout.dim,):
        raise ValueError(f"The action has shape {flat.shape}, expected ({layout.dim},).")
    native: list[NDArray[np.float64]] = []
    start = 0
    for side in layout.sides:
        native.append(to_native_side(layout, side, flat[start : start + side.dim]))
        start += side.dim
    return tuple(native)
