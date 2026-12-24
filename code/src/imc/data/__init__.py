"""Synthetic data generation and analytic reference quantities."""

from imc.data.config import GaussianSpec, load_config, validate_config
from imc.data.augmentation import append_independent_noise, select_features
from imc.data.generator import generate, sample_named_splits, sample_split
from imc.data.oracles import bayes_posterior, population_one_step
from imc.data.mixed import (MixedSpec, mixed_bayes_posterior, sample_mixed_splits,
                            validate_mixed_config)

__all__ = [
    "GaussianSpec", "load_config", "validate_config", "sample_split", "sample_named_splits", "generate",
    "bayes_posterior", "population_one_step", "append_independent_noise", "select_features",
    "MixedSpec", "validate_mixed_config", "sample_mixed_splits", "mixed_bayes_posterior",
]
