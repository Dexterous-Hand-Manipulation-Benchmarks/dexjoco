import ctypes.util
import importlib
from pathlib import Path

import pytest

from dexjoco_bench.setup import PATCH_DIR, is_applied, patches


def test_patches_exist() -> None:
    assert patches(), f"no patches in {PATCH_DIR}"


@pytest.mark.parametrize("patch", patches(), ids=lambda p: p.name)
def test_patch_is_applied(patch: Path) -> None:
    assert is_applied(patch), f"run `uv run dexjoco-bench-setup` ({patch})"


def test_libm_is_loaded_portably() -> None:
    numerics = importlib.import_module("dexjoco.numerics")

    assert ctypes.util.find_library("m") is not None
    assert numerics._fma(2.0, 3.0, 1.0) == 7.0


def no_library(name: str) -> None:
    return None


def test_missing_libm_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    numerics = importlib.import_module("dexjoco.numerics")
    monkeypatch.setattr(ctypes.util, "find_library", no_library)
    try:
        with pytest.raises(OSError, match="libm not found"):
            importlib.reload(numerics)
    finally:
        monkeypatch.undo()
        importlib.reload(numerics)
