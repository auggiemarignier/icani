"""Common types."""

from typing import Protocol

import numpy as np

type seven_arrays = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


class TracerRegions(Protocol):
    """Protocol describing a composite region usable by the forward model."""

    def ray_distances_per_region(
        self, origin: np.ndarray, direction: np.ndarray
    ) -> np.ndarray:
        """Calculate the distance each ray travels in each region."""
        ...
