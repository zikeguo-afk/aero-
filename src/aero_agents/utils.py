from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

# Accepts IDs like F_D_WM_WW_0001 or E_S_WWC_WM_315.
DESIGN_ID_PATTERN = re.compile(r"^[A-Z]_[A-Z]_[A-Z]{2,3}_[A-Z]{2}_[0-9]{3,4}$")


def parse_design_id_from_name(name: str) -> Optional[str]:
    """Extract canonical design id from a file name.

    Uses the first five underscore-separated tokens, which matches both
    "*_25strokes_seed0.png" and plain id-based image names.
    """

    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) >= 5:
        candidate = "_".join(parts[:5])
        if DESIGN_ID_PATTERN.match(candidate):
            return candidate

    match = re.search(r"[A-Z]_[A-Z]_[A-Z]{2,3}_[A-Z]{2}_[0-9]{3,4}", stem)
    if match:
        candidate = match.group(0)
        if DESIGN_ID_PATTERN.match(candidate):
            return candidate

    return None


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_vector(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vec = vec.astype(np.float32, copy=False)
    denom = float(np.linalg.norm(vec))
    if denom <= eps:
        return vec
    return vec / denom


def stable_hash_int(value: str, bits: int = 64) -> int:
    raw = hashlib.sha256(value.encode("utf-8")).hexdigest()
    chars = max(1, bits // 4)
    return int(raw[:chars], 16)
