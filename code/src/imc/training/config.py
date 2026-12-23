"""Common validation of fixed-budget shared-policy training protocols."""
from __future__ import annotations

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
