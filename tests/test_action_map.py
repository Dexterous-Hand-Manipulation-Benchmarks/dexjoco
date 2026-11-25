import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_bench.action_map import to_native, to_native_side
from dexjoco_bench.spec import TCP_DELTA_DIMS, ActionLayout, SideActionLayout

from .helpers import FAKE_MAX_ROTATION, FAKE_MAX_TRANSLATION, fake_spec

SPEC = fake_spec()
LAYOUT = SPEC.action
SIDE = LAYOUT.sides[0]


def hand_action(*values: float) -> NDArray[np.float32]:
    return np.r_[np.zeros(TCP_DELTA_DIMS), values].astype(np.float32)


def test_zero_action_holds_home_and_does_not_move_the_tcp() -> None:
    native = to_native_side(LAYOUT, SIDE, np.zeros(SIDE.dim, dtype=np.float32))
    assert np.array_equal(native[:TCP_DELTA_DIMS], np.zeros(TCP_DELTA_DIMS))
    assert np.array_equal(native[TCP_DELTA_DIMS:], SIDE.home)


def test_plus_and_minus_one_reach_the_control_limits_of_each_joint() -> None:
    upper = to_native_side(LAYOUT, SIDE, hand_action(1, 1, 1))[TCP_DELTA_DIMS:]
    lower = to_native_side(LAYOUT, SIDE, hand_action(-1, -1, -1))[TCP_DELTA_DIMS:]
    assert np.array_equal(upper, SIDE.ctrl_high)
    assert np.array_equal(lower, SIDE.ctrl_low)


def test_each_side_of_home_has_its_own_gain() -> None:
    half_up = to_native_side(LAYOUT, SIDE, hand_action(0, 0, 0.5))[-1]
    half_down = to_native_side(LAYOUT, SIDE, hand_action(0, 0, -0.5))[-1]
    assert half_up == pytest.approx(SIDE.home[2] + 0.5 * (SIDE.ctrl_high[2] - SIDE.home[2]))
    assert half_down == pytest.approx(SIDE.home[2] - 0.5 * (SIDE.home[2] - SIDE.ctrl_low[2]))
    assert half_up - SIDE.home[2] != pytest.approx(SIDE.home[2] - half_down)


def test_tcp_deltas_are_linear_up_to_upstream_limits() -> None:
    action = np.zeros(SIDE.dim, dtype=np.float32)
    action[[0, 3]] = [1.0, -0.5]
    native = to_native_side(LAYOUT, SIDE, action)
    assert native[0] == pytest.approx(FAKE_MAX_TRANSLATION)
    assert native[3] == pytest.approx(-0.5 * FAKE_MAX_ROTATION)


def test_out_of_range_actions_are_clipped_inside_the_bounds_upstream_checks() -> None:
    native = to_native_side(LAYOUT, SIDE, np.full(SIDE.dim, 7.0))
    assert np.all(native[:3] <= FAKE_MAX_TRANSLATION)
    assert np.all(native[3:6] <= FAKE_MAX_ROTATION)
    assert np.array_equal(native[TCP_DELTA_DIMS:], SIDE.ctrl_high)
    assert native.dtype == np.float64


def test_joint_with_home_at_a_limit_stays_finite() -> None:
    side = SideActionLayout("right", ("a",), (0.0,), (0.0,), (2.0,))
    layout = ActionLayout((side,), FAKE_MAX_TRANSLATION, FAKE_MAX_ROTATION)
    negative = to_native_side(layout, side, np.r_[np.zeros(TCP_DELTA_DIMS), -1.0])
    assert negative[-1] == 0.0


def test_bimanual_actions_are_concatenated_right_then_left() -> None:
    left = SideActionLayout("left", ("a",), (0.0,), (-1.0,), (1.0,))
    layout = ActionLayout((SIDE, left), FAKE_MAX_TRANSLATION, FAKE_MAX_ROTATION)
    flat = np.zeros(layout.dim)
    flat[SIDE.dim + TCP_DELTA_DIMS] = 1.0
    native = to_native(layout, flat)
    assert list(native) == ["right", "left"]
    assert np.array_equal(native["right"][TCP_DELTA_DIMS:], SIDE.home)
    assert native["left"][-1] == 1.0


def test_wrong_action_size_is_an_error_naming_the_expected_size() -> None:
    with pytest.raises(ValueError, match="expected"):
        to_native(LAYOUT, np.zeros(3))
