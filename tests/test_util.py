"""sokubot.util: each helper against a frozen copy of the implementation it replaced.

The `_old_*` functions below are the pre-refactor bodies, copied verbatim. They stay here so the equivalence can
still be checked after the originals were deleted from the scripts.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from sokubot.util.device import default_device
from sokubot.util.npzio import load_npz_dict


def _old_load(p: Path) -> dict:  # scripts/guard_shift.py, upstream.py, copycat_check.py at 669431a
    z = np.load(p)
    return {k: z[k] for k in z.files}


def _old_device_expr() -> str:  # the inline `--device` default in ten scripts at 669431a
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("seed", range(8))
def test_load_npz_dict_matches_old_load_on_random_files(tmp_path, seed):
    rng = np.random.default_rng(seed)
    arrays = {}
    for i in range(int(rng.integers(1, 6))):
        shape = tuple(int(s) for s in rng.integers(0, 7, size=int(rng.integers(0, 4))))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            arrays[f"f{i}"] = rng.normal(size=shape).astype(np.float32)
        elif kind == 1:
            arrays[f"i{i}"] = rng.integers(-5, 5, size=shape).astype(np.int64)
        else:
            arrays[f"b{i}"] = rng.random(size=shape) > 0.5
    p = tmp_path / f"r{seed}.npz"
    np.savez(p, **arrays)
    new, old = load_npz_dict(p), _old_load(p)
    assert list(new) == list(old) == list(arrays)
    for k in old:
        assert new[k].dtype == old[k].dtype and new[k].shape == old[k].shape
        np.testing.assert_array_equal(new[k], old[k])


def test_load_npz_dict_accepts_str_and_path(tmp_path):
    p = tmp_path / "a.npz"
    np.savez(p, x=np.arange(3))
    assert list(load_npz_dict(str(p))) == list(load_npz_dict(p)) == ["x"]


@pytest.mark.parametrize("cuda", [True, False])
def test_default_device_matches_old_expression(monkeypatch, cuda):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert default_device() == _old_device_expr() == ("cuda" if cuda else "cpu")


def test_scripts_keep_the_names_other_code_imports():
    """Deleting a duplicate must not delete the name: other scripts do `from scripts.X import load`."""
    from scripts import copycat_check, guard_shift, upstream

    for mod in (copycat_check, guard_shift, upstream):
        assert mod.load is load_npz_dict
