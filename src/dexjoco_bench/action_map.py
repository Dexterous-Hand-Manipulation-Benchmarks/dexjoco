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


def _tcp_scales(layout: ActionLayout) -> NDArray[np.float64]:
    """The upstream value of the action 1 per TCP dimension: the translation and rotation bounds."""
    return np.r_[[layout.max_translation] * TCP_TRANSLATION_DIMS, [layout.max_rotation] * TCP_ROTATION_DIMS]


def to_native_side(layout: ActionLayout, side: SideActionLayout, action: ArrayLike) -> NDArray[np.float64]:
    """One side's upstream action: TCP deltas and hand targets, both linear in the action.

    A hand target is the point of the actuator's control range at fraction (a + 1) / 2: -1 is the lower limit, +1 the
    upper one, whatever the home posture.

    Rescaled and clipped in float64 so that upstream's bound checks (tolerance 1e-9) cannot fire.
    """
    unit = np.clip(np.asarray(action, dtype=np.float64), -ACTION_LIMIT, ACTION_LIMIT)
    if unit.shape != (side.dim,):
        raise ValueError(f"The {side.side} action has shape {unit.shape}, expected ({side.dim},).")
    tcp: NDArray[np.float64] = unit[:TCP_DELTA_DIMS] * _tcp_scales(layout)
    hand_unit = unit[TCP_DELTA_DIMS:]
    fraction = (hand_unit + 1.0) / 2.0
    hand: NDArray[np.float64] = np.asarray(side.ctrl_low) * (1.0 - fraction) + np.asarray(side.ctrl_high) * fraction
    return np.concatenate([tcp, hand])


def from_native_side(layout: ActionLayout, side: SideActionLayout, native: ArrayLike) -> NDArray[np.float64]:
    """The agent action that `to_native_side` maps to this upstream action, e.g. to replay a recorded action.

    A recorded action lies inside the bounds, so the result is inside [-1, 1] up to rounding; it is not clipped.
    """
    values = np.asarray(native, dtype=np.float64)
    if values.shape != (side.dim,):
        raise ValueError(f"The {side.side} native action has shape {values.shape}, expected ({side.dim},).")
    tcp: NDArray[np.float64] = values[:TCP_DELTA_DIMS] / _tcp_scales(layout)
    low, high = np.asarray(side.ctrl_low), np.asarray(side.ctrl_high)
    hand: NDArray[np.float64] = 2.0 * (values[TCP_DELTA_DIMS:] - low) / (high - low) - 1.0
    return np.concatenate([tcp, hand])


def from_native(layout: ActionLayout, native: NativeAction) -> NDArray[np.float64]:
    """The flat agent action of the upstream action of every side."""
    return np.concatenate(
        [from_native_side(layout, side, part) for side, part in zip(layout.sides, native, strict=True)]
    )


def home_action(layout: ActionLayout) -> NDArray[np.float32]:
    """The scripted floor policy: no TCP motion and every hand held at its home posture, as an agent action."""
    home = tuple(np.r_[np.zeros(TCP_DELTA_DIMS), side.home] for side in layout.sides)
    return from_native(layout, home).astype(np.float32)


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
