"""Small specs and fakes shared by the tests; no mujoco."""

from typing import cast

import torch

from dexjoco_bench.fake_sim import FAKE_MEASURES, FAKE_OBS_DIM
from dexjoco_bench.spec import (
    ActionLayout,
    EndSemantics,
    ObsBlock,
    ObservationLayout,
    SeedPolicy,
    SideActionLayout,
    TaskSpec,
)

FAKE_HORIZON = 5
FAKE_TRAIN_START = 1_000
FAKE_TRAIN_WIDTH = 1_000_000
FAKE_EXCLUDED = ((0, 500), (2_000_000, 2_000_150))
FAKE_MAX_TRANSLATION = 0.02
FAKE_MAX_ROTATION = 0.03
FAKE_GAMMA = 0.99


def fake_spec(
    home: tuple[float, ...] = (0.5, 0.0, -0.25),
    low: tuple[float, ...] = (0.0, -1.0, -1.0),
    high: tuple[float, ...] = (1.0, 1.0, 0.75),
    horizon: int = FAKE_HORIZON,
) -> TaskSpec:
    side = SideActionLayout("right", ("a", "b", "c"), home, low, high)
    return TaskSpec(
        task="fake",
        hand="fake",
        horizon=horizon,
        control_dt=0.05,
        gamma=FAKE_GAMMA,
        end_semantics=EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES,
        action=ActionLayout((side,), FAKE_MAX_TRANSLATION, FAKE_MAX_ROTATION),
        observation=ObservationLayout((ObsBlock("state", FAKE_OBS_DIM, privileged=False),), state_mask=(True,)),
        progress=FAKE_MEASURES,
        seeds=SeedPolicy(FAKE_EXCLUDED, FAKE_TRAIN_START, FAKE_TRAIN_WIDTH),
    )


def listed(tensor: torch.Tensor) -> list[float]:
    return cast(list[float], tensor.tolist())  # pyright: ignore[reportUnknownMemberType]
