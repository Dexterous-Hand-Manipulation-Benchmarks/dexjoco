import pickle

import pytest

from dexjoco_bench.spec import ObsBlock, ObservationLayout, SeedPolicy, SideActionLayout

from .helpers import FAKE_EXCLUDED, FAKE_TRAIN_START, FAKE_TRAIN_WIDTH, fake_spec

EPISODES = 200


def test_spec_survives_pickling_unchanged() -> None:
    spec = fake_spec()
    assert pickle.loads(pickle.dumps(spec)) == spec


def test_consecutive_episodes_of_one_worker_get_different_scenes() -> None:
    seeds = fake_spec().seeds
    drawn = [seeds.scene_seed(run_seed=3, worker_id=0, episode=e) for e in range(EPISODES)]
    assert len(set(drawn)) == EPISODES


def test_same_run_seed_gives_the_same_sequence_and_workers_differ() -> None:
    seeds = fake_spec().seeds
    first = [seeds.scene_seed(3, 1, e) for e in range(10)]
    assert first == [seeds.scene_seed(3, 1, e) for e in range(10)]
    assert first != [seeds.scene_seed(3, 2, e) for e in range(10)]
    assert first != [seeds.scene_seed(4, 1, e) for e in range(10)]


def test_training_seeds_stay_in_the_training_range_outside_excluded_ranges() -> None:
    seeds = fake_spec().seeds
    for worker in range(4):
        for episode in range(EPISODES):
            seed = seeds.scene_seed(0, worker, episode)
            assert FAKE_TRAIN_START <= seed < FAKE_TRAIN_START + FAKE_TRAIN_WIDTH
            assert not seeds.is_excluded(seed)


def test_training_range_overlapping_an_excluded_range_is_refused() -> None:
    with pytest.raises(ValueError, match="overlaps the excluded ranges"):
        SeedPolicy(FAKE_EXCLUDED, train_start=FAKE_EXCLUDED[1][0] - 10, train_width=FAKE_TRAIN_WIDTH)


def test_observation_slices_follow_the_block_order() -> None:
    layout = ObservationLayout((ObsBlock("a", 3, False), ObsBlock("b", 2, True)), state_mask=(True,))
    assert layout.slice_of("b") == slice(3, 5)
    assert layout.dim == 5
    assert layout.proprioceptive_dim == 3
    with pytest.raises(KeyError, match="No observation block named 'c'"):
        layout.slice_of("c")


def test_side_with_home_at_a_limit_names_the_joint_and_the_dead_side() -> None:
    side = SideActionLayout("right", ("a", "b"), (0.0, 0.5), (0.0, 0.0), (1.0, 1.0))
    assert side.zero_width_sides == ("a:down",)
    assert fake_spec().action.sides[0].zero_width_sides == ()
