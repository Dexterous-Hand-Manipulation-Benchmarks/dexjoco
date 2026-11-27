import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_bench.action_map import from_native, from_native_side, home_action, to_native, to_native_side
from dexjoco_bench.fake_sim import FAKE_MAX_ROTATION, FAKE_MAX_TRANSLATION, fake_spec
from dexjoco_bench.spec import TCP_DELTA_DIMS, ActionLayout, SideActionLayout

SPEC = fake_spec()
LAYOUT = SPEC.action
SIDE = LAYOUT.sides[0]


def hand_action(*values: float) -> NDArray[np.float32]:
    return np.r_[np.zeros(TCP_DELTA_DIMS), values].astype(np.float32)


def test_zero_action_is_the_middle_of_each_hand_range_and_does_not_move_the_tcp() -> None:
    native = to_native_side(LAYOUT, SIDE, np.zeros(SIDE.dim, dtype=np.float32))
    assert np.array_equal(native[:TCP_DELTA_DIMS], np.zeros(TCP_DELTA_DIMS))
    assert np.allclose(native[TCP_DELTA_DIMS:], (np.asarray(SIDE.ctrl_low) + np.asarray(SIDE.ctrl_high)) / 2)


def test_plus_and_minus_one_reach_the_control_limits_of_each_joint() -> None:
    upper = to_native_side(LAYOUT, SIDE, hand_action(1, 1, 1))[TCP_DELTA_DIMS:]
    lower = to_native_side(LAYOUT, SIDE, hand_action(-1, -1, -1))[TCP_DELTA_DIMS:]
    assert np.array_equal(upper, SIDE.ctrl_high)
    assert np.array_equal(lower, SIDE.ctrl_low)


def test_hand_targets_are_linear_over_the_whole_range_whatever_the_home_posture() -> None:
    quarter = to_native_side(LAYOUT, SIDE, hand_action(-0.5, -0.5, -0.5))[TCP_DELTA_DIMS:]
    low, high = np.asarray(SIDE.ctrl_low), np.asarray(SIDE.ctrl_high)
    assert np.allclose(quarter, low + 0.25 * (high - low))


def hand_unit(target: NDArray[np.float64]) -> NDArray[np.float64]:
    """The hand part of the agent action that targets `target`."""
    return from_native_side(LAYOUT, SIDE, np.r_[np.zeros(TCP_DELTA_DIMS), target])[TCP_DELTA_DIMS:]


def test_the_inverse_map_recovers_the_target_in_float64_and_within_float32_resolution() -> None:
    low, high = np.asarray(SIDE.ctrl_low), np.asarray(SIDE.ctrl_high)
    span = high - low
    targets = low + np.random.default_rng(0).uniform(0.0, 1.0, size=(100, len(low))) * span
    for target in targets:
        exact = to_native_side(LAYOUT, SIDE, np.r_[np.zeros(TCP_DELTA_DIMS), hand_unit(target)])
        assert np.all(np.abs(exact[TCP_DELTA_DIMS:] - target) <= span * 2.0**-50)
        stored = hand_unit(target).astype(np.float32)  # what a method's float32 policy outputs
        rounded = to_native_side(LAYOUT, SIDE, np.r_[np.zeros(TCP_DELTA_DIMS), stored])
        assert np.all(np.abs(rounded[TCP_DELTA_DIMS:] - target) <= span * 2.0**-23)


def test_the_inverse_map_round_trips_a_whole_native_action_including_the_tcp_deltas_in_float64() -> None:
    low, high = np.asarray(SIDE.ctrl_low), np.asarray(SIDE.ctrl_high)
    scales = np.r_[[FAKE_MAX_TRANSLATION] * 3, [FAKE_MAX_ROTATION] * 3]
    rng = np.random.default_rng(1)
    for _ in range(100):
        native = np.r_[
            rng.uniform(-1.0, 1.0, TCP_DELTA_DIMS) * scales, low + rng.uniform(0.0, 1.0, len(low)) * (high - low)
        ]
        action = from_native_side(LAYOUT, SIDE, native)
        assert np.all(np.abs(action) <= 1.0) and action.dtype == np.float64
        back = to_native_side(LAYOUT, SIDE, action)
        assert np.all(np.abs(back - native) <= np.r_[scales, high - low] * 2.0**-50)
        assert np.array_equal(from_native(LAYOUT, (native,)), action)


def test_the_inverse_map_refuses_a_native_action_of_the_wrong_size() -> None:
    with pytest.raises(ValueError, match="expected"):
        from_native_side(LAYOUT, SIDE, np.zeros(SIDE.dim - 1))


def test_the_inverse_map_names_the_home_posture_as_an_agent_action() -> None:
    low, high = np.asarray(SIDE.ctrl_low), np.asarray(SIDE.ctrl_high)
    assert np.allclose(hand_unit(np.asarray(SIDE.home)), 2 * (np.asarray(SIDE.home) - low) / (high - low) - 1)
    assert np.array_equal(hand_unit(low), -np.ones(len(low)))
    assert np.array_equal(hand_unit(high), np.ones(len(high)))


def test_tcp_deltas_scale_the_action_by_the_translation_and_rotation_limits() -> None:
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


def test_bimanual_actions_are_concatenated_right_then_left() -> None:
    left = SideActionLayout("left", ("a",), (0.0,), (-1.0,), (1.0,))
    layout = ActionLayout((SIDE, left), FAKE_MAX_TRANSLATION, FAKE_MAX_ROTATION)
    flat = np.zeros(layout.dim)
    flat[SIDE.dim + TCP_DELTA_DIMS] = 1.0
    native = to_native(layout, flat)
    assert len(native) == len(layout.sides)  # one action per side, in the order of `layout.sides`
    assert np.array_equal(native[0][TCP_DELTA_DIMS:], (np.asarray(SIDE.ctrl_low) + np.asarray(SIDE.ctrl_high)) / 2)
    assert native[1][-1] == 1.0


def test_wrong_action_size_is_an_error_naming_the_expected_size() -> None:
    with pytest.raises(ValueError, match="expected"):
        to_native(LAYOUT, np.zeros(3))


def test_home_action_maps_to_the_home_posture_without_tcp_motion() -> None:
    native = to_native(LAYOUT, home_action(LAYOUT))[0]
    assert np.array_equal(native[:TCP_DELTA_DIMS], np.zeros(TCP_DELTA_DIMS))
    assert np.allclose(native[TCP_DELTA_DIMS:], SIDE.home, atol=1e-6)  # float32 action
