"""Forward modelling."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, Self

import numpy as np
from sampling.likelihood._base import ForwardBase
from tti.elastic.voigt import tilted_transverse_isotropic_tensor as ttitv
from tti.traveltimes.paths import calculate_path_direction_vector
from tti.traveltimes.traveltimes import calculate_relative_traveltime_voigt

from ._types import TracerRegions, seven_arrays


def lonlatrad_to_xyz(lonlatrad: np.ndarray) -> np.ndarray:
    """Convert (lon, lat, radius) to Cartesian (x, y, z) coordinates.

    Parameters
    ----------
    lonlatrad : np.ndarray, shape (..., 3)
        Array of longitude (degrees), latitude (degrees), and radius (km).

    Returns
    -------
    xyz : np.ndarray, shape (..., 3)
        Array of Cartesian coordinates in km.
    """
    lon = np.radians(lonlatrad[..., 0])
    lat = np.radians(lonlatrad[..., 1])
    r = lonlatrad[..., 2]

    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)

    return np.stack([x, y, z], axis=-1)


def determine_weights(
    region: TracerRegions, ic_in: np.ndarray, path_directions: np.ndarray
) -> np.ndarray:
    """Determine weights for each path based on the distance travelled in each region.

    Parameters
    ----------
    region : TracerRegions
        The composite region defining the geometry and properties of the inner core.
    ic_in : ndarray, shape (num_paths, 3)
        Entry points of paths into the inner core (longitude (deg), latitude (deg), radius (km)).
    path_directions : ndarray, shape (num_paths, 3)
        Direction vectors for each path.

    Returns
    -------
    weights : ndarray, shape (1, num_segments, num_paths)
        Fractional distance of each path in each segment.  Additional axis for broadcasting with travel time calculator.
    """
    segment_distances = region.ray_distances_per_region(
        lonlatrad_to_xyz(ic_in), path_directions
    )
    total_distances = segment_distances.sum(axis=1)
    weights = segment_distances / total_distances[:, None]
    return weights.T[None, ...]


class Parametriser(Protocol):
    """Something that splits an input array into A, C, F, L, N, eta1, eta2."""

    def to_parameters(self, m: np.ndarray) -> seven_arrays:
        """Split an input array into A, C, F, L, N, eta1, eta2."""
        ...


@dataclass(frozen=True)
class ForwardState:
    """Immutable state holding everything the forward model needs that is constant."""

    parametriser: Parametriser
    geometry_factory: Callable[..., TracerRegions]  # potentially a partial
    ic_in: np.ndarray  # (npaths, 3)
    ic_out: np.ndarray  # (npaths, 3)
    normalisation: float
    tti_param_slice: slice
    geometry_param_slice: slice
    path_directions: np.ndarray = field(init=False)  # (npaths, 3)

    def __post_init__(self) -> None:
        """Post-initialisation setting of derived attributes."""
        object.__setattr__(
            self,
            "path_directions",
            calculate_path_direction_vector(self.ic_in, self.ic_out),
        )


def _calculate_dt(
    tti_params: np.ndarray,
    parametriser: Parametriser,
    path_directions: np.ndarray,
    normalisation: float,
) -> np.ndarray:
    tti_params = np.atleast_2d(tti_params)  # just to be safe
    A, C, F, L, N, eta1, eta2 = parametriser.to_parameters(tti_params)
    D = ttitv(A, C, F, L, N, eta1, eta2)
    return calculate_relative_traveltime_voigt(path_directions, D, normalisation)


def _calculate_geometry_weights(
    geometry_params: np.ndarray,
    geometry_factory: Callable[..., TracerRegions],
    weights_shape: tuple[int, int, int],  # (batch, cells, paths)
    ic_in: np.ndarray,
    path_directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    geometry_params = np.atleast_2d(geometry_params)  # just to be safe
    weights = np.zeros(weights_shape)
    invalid = np.zeros(weights.shape[0], dtype=bool)
    for i, params in enumerate(geometry_params):  #  Regions aren't vectorised
        try:
            region = geometry_factory(*params)
        except ValueError:
            invalid[i] = True
        else:
            weights[i] = determine_weights(
                region,
                ic_in,
                path_directions,
            )
    return weights, invalid


class Forward(ForwardBase[ForwardState]):
    """Forward modelling object that separates a model vector into tti params and geometrical parameters, computes weights and traveltimes."""

    state: ForwardState
    _static_weights: np.ndarray | None
    _static_all_invalid: bool

    def __init__(self, state: ForwardState) -> None:
        self.state = state
        # Precompute weights when there are no geometry parameters (empty slice).
        self._static_weights = None
        self._static_all_invalid = False
        geom_slice = self.state.geometry_param_slice
        is_empty = (
            (geom_slice.start is None and geom_slice.stop == 0)
            or (geom_slice.start == 0 and geom_slice.stop == 0)
            or (
                geom_slice.start is not None
                and geom_slice.stop is not None
                and geom_slice.start == geom_slice.stop
            )
        )
        if is_empty:
            try:
                region = self.state.geometry_factory()
            except Exception:
                # If the factory fails without params, mark all outputs invalid.
                self._static_all_invalid = True
                self._static_weights = None
            else:
                self._static_weights = determine_weights(
                    region, self.state.ic_in, self.state.path_directions
                )

    @classmethod
    def from_state(cls, state: ForwardState) -> Self:
        """Initialise from state."""
        return cls(state)

    def __call__(self, model_params: np.ndarray) -> np.ndarray:
        """Apply the forward model."""

        model_params = np.atleast_2d(model_params)
        tti_params = model_params[:, self.state.tti_param_slice]
        dt = _calculate_dt(
            tti_params,
            self.state.parametriser,
            self.state.path_directions,
            self.state.normalisation,
        )

        # If we precomputed static weights (no geometry parameters), reuse them
        if self._static_weights is not None:
            weights = self._static_weights
            invalid = np.zeros(dt.shape[0], dtype=bool)
        elif self._static_all_invalid:
            # Geometry factory failed without params: mark all batches invalid
            weights = np.zeros(dt.shape)
            invalid = np.ones(dt.shape[0], dtype=bool)
        else:
            geometry_params = model_params[:, self.state.geometry_param_slice]
            weights, invalid = _calculate_geometry_weights(
                geometry_params,
                self.state.geometry_factory,
                dt.shape,
                self.state.ic_in,
                self.state.path_directions,
            )

        out = np.sum(weights * dt, axis=-2)
        out[invalid] = np.inf

        return out
