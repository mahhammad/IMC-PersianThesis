"""Common validation of fixed-budget matrix-policy training protocols."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from imc.walk import WalkParameters


def validate_training_protocol(cfg: dict) -> tuple[WalkParameters, dict, int]:
    w, t, batch = cfg["walk"], cfg["train"], cfg["batch_size"]
    params = WalkParameters(w["beta"], w["lambda"], w["horizon"])
    if type(t["updates"]) is not int or t["updates"] < 1:
        raise ValueError("updates must be positive")
    if any(not np.isfinite(t[key]) or t[key] <= 0 for key in ("learning_rate", "temperature")):
        raise ValueError("learning rate and temperature must be positive and finite")
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size must be positive")
    return params, t, batch


def load_seeded_protocol(path):
    """Read the fixed-budget protocol shared by paired-seed experiments."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    params, settings, batch = validate_training_protocol(cfg)
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("at least two distinct nonnegative integer data seeds are required")
    return params, settings, seeds, batch
