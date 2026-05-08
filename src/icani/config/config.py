"""Configuring a sampling experiment."""

import os
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FactoryConfig(BaseModel):
    """Declarative config for a callable/constructor."""

    name: str
    args: list[Any] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)


class RegionSpec(BaseModel):
    """Wrapper describing one region in the ordered composite geometry.

    - `factory` is a `FactoryConfig` describing how to construct the region.
    - `nparams` is how many entries this region consumes from the sampled geometry vector.
    """

    factory: FactoryConfig
    nparams: int = 0


class PriorsConfig(BaseModel):
    """Overall configuration for prior distributions."""

    components: list[dict[str, Any]]


class SamplingConfig(BaseModel):
    """Configuration for MCMC sampling."""

    nwalkers: int
    nsteps: int
    progress: bool = True
    parallel: bool | int = Field(default_factory=lambda: os.cpu_count() or 0)


type SliceLike = str | Sequence[int | None] | slice


class ForwardModelConfig(BaseModel):
    """Configure the forward model with a priori choices e.g. related to the parametrisation.

    Things relating to the data e.g. paths are not included in this object.
    """

    parametriser: FactoryConfig
    regions: list[RegionSpec]
    normalisation: float = 1.0
    tti_param_slice: SliceLike
    geometry_param_slice: SliceLike

    @field_validator("tti_param_slice", mode="before")
    def _coerce_tti_slice(cls, v: Any) -> slice:
        return _parse_slice(v)

    @field_validator("geometry_param_slice", mode="before")
    def _coerce_geometry_slice(cls, v: Any) -> slice:
        return _parse_slice(v)

    model_config = ConfigDict(arbitrary_types_allowed=True)


def _parse_slice(v: SliceLike) -> slice:
    if isinstance(v, slice):
        return v
    if isinstance(v, (list, tuple)):
        parts = list(v)
    elif isinstance(v, str):
        if v.strip() == ":" or v.strip() == "":
            return slice(None)
        parts = v.split(":")
        parts = [p if p != "" else None for p in parts]
    else:
        raise TypeError("slice must be a slice, str or list/tuple")

    parsed: list[int | None] = []
    for p in parts:
        if p is None:
            parsed.append(None)
        else:
            parsed.append(int(p))
    while len(parsed) < 3:
        parsed.append(None)
    return slice(parsed[0], parsed[1], parsed[2])
