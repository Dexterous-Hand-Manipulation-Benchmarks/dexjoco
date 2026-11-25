import numpy as np

from dexjoco_bench.state_layout import STATE_DIM, state_mask


def test_single_right_arm_uses_its_tcp_slot_and_its_hand_joints() -> None:
    used = np.flatnonzero(state_mask({"right": 12}))
    assert used.tolist() == [*range(0, 7), *range(14, 26)]


def test_left_side_is_placed_after_the_right_one() -> None:
    used = np.flatnonzero(state_mask({"right": 2, "left": 3}))
    assert used.tolist() == [*range(0, 14), 14, 15, 46, 47, 48]
    assert len(state_mask({})) == STATE_DIM
