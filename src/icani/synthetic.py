"""Functions to setup synthetic experiments."""

import numpy as np

from .const import IC_RADIUS


def mw_sampling(L: int) -> tuple[np.ndarray, np.ndarray]:
    """Equally spaced points on a sphere using McEwen & Wiaux (2011) sampling."""

    t = np.arange(0, L).astype(np.float64)[:-1]  # ignore south pole
    thetas = (2 * t + 1) * np.pi / (2 * L - 1)
    p = np.arange(0, 2 * L - 1).astype(np.float64)
    phis = 2 * p * np.pi / (2 * L - 1)

    lats = 90.0 - np.degrees(thetas)
    lons = np.degrees(phis) - 180.0
    return lons, lats


def create_paths(source_spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Create entry and exit points for paths through the inner core.

    Entry and exit points are generated on a regular grid defined by the source spacing, with the receivers placed halfway between the sources.

    Parameters
    ----------
    source_spacing : float
        Spacing between sources in degrees.

    Returns
    -------
    ic_in : ndarray, shape (num_paths, 3)
        Entry points of paths into the inner core (longitude (deg), latitude (deg), radius (km)).
    ic_out : ndarray, shape (num_paths, 3)
        Exit points of paths from the inner core (longitude (deg), latitude (deg), radius (km)).
    """

    lon_sources, lat_sources = mw_sampling(int(180 // source_spacing))
    lon_receivers = lon_sources + source_spacing / 2
    lat_receivers = lat_sources
    sources = np.array(
        [(lon, lat, IC_RADIUS) for lat in lat_sources for lon in lon_sources]
    )
    receivers = np.array(
        [(lon, lat, IC_RADIUS) for lat in lat_receivers for lon in lon_receivers]
    )
    n_sources = sources.shape[0]
    n_receivers = receivers.shape[0]

    ic_in = np.repeat(sources, n_receivers, axis=0)
    ic_out = np.tile(receivers, (n_sources, 1))
    return ic_in, ic_out


def gaussian_noise(
    rng: np.random.Generator, scale: np.ndarray | float, shape: tuple[int, ...]
) -> np.ndarray:
    """Create some zero-mean gaussian noise."""
    return rng.normal(loc=0.0, scale=scale, size=shape)
