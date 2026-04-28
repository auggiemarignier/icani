"""A container to hold the results from sampling."""

from dataclasses import dataclass

import numpy as np

from .hypothesis import Hypothesis


@dataclass(frozen=True)
class SamplingResult:
    """Container for sampling results."""

    samples: np.ndarray
    ln_prob: np.ndarray
    hypothesis: Hypothesis
