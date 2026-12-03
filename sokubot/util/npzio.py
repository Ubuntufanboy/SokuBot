"""Reading `.npz` files."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_npz_dict(p: Path) -> dict:
    """Every array in an `.npz` as a plain dict (lifted from the `load` in guard_shift/upstream/copycat_check)."""
    z = np.load(p)
    return {k: z[k] for k in z.files}
