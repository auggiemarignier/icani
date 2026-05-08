"""
Builder helpers to construct callables and region composites from config models.

This module keeps construction logic out of the Pydantic config models so the
models remain pure data and easy to test/serialize.
"""

from collections.abc import Callable
from typing import Any

from icani._types import TracerRegions
from icani.config.config import FactoryConfig, RegionSpec


class GeometryFactory:
    """Picklable callable that builds a CompositeRegion from params."""

    def __init__(self, region_specs: list[RegionSpec], registry: dict[str, Any]):
        if "CompositeRegion" not in registry:
            raise KeyError("Registry must provide a 'CompositeRegion' callable")
        self.region_specs = region_specs
        self.registry = registry

    def _flat_list_from_args(self, params: tuple[Any, ...]) -> list[Any]:
        if len(params) == 1 and isinstance(params[0], (list, tuple)):
            return list(params[0])
        return list(params)

    def __call__(self, *params: Any) -> TracerRegions:
        """Create the CompositeRegion."""
        flat = self._flat_list_from_args(params)
        offset = 0
        instantiated = []
        for rs in self.region_specs:
            n = int(rs.nparams)
            sub = flat[offset : offset + n] if n > 0 else []
            obj = instantiate(rs.factory, self.registry, variable_params=sub)
            if hasattr(obj, "regions"):  # in case it's already a CompositeRegion
                instantiated += obj.regions
            else:
                instantiated.append(obj)
            offset += n
        composite_ctor = self.registry["CompositeRegion"]
        return composite_ctor(instantiated)


def build_callable(
    factory_cfg: FactoryConfig, registry: dict[str, Any]
) -> Callable[..., Any]:
    """Return a callable with fixed args/kwargs bound from the registry entry.

    The returned callable accepts additional positional args (e.g. sampled params).
    """
    if factory_cfg.name not in registry:
        raise KeyError(f"Factory name {factory_cfg.name!r} not found in registry")
    factory = registry[factory_cfg.name]

    def call(*args: Any, **kwargs: Any) -> Any:
        # combine fixed args/kwargs with provided ones
        return factory(*factory_cfg.args, *args, **{**factory_cfg.kwargs, **kwargs})

    return call


def instantiate(
    factory_cfg: FactoryConfig,
    registry: dict[str, Any],
    variable_params: list[Any] | None = None,
) -> Any:
    """Instantiate the factory using any variable parameters.

    Calls `build_callable(...)` and invokes it with `variable_params`.
    """
    call = build_callable(factory_cfg, registry)
    if not variable_params:
        return call()
    return call(*list(variable_params))


def build_geometry_callable(
    regions_raw: list[dict[str, Any]] | list[RegionSpec], registry: dict[str, Any]
) -> Callable[..., TracerRegions]:
    """Return a callable that builds a CompositeRegion from flat geometry params.

    `regions_raw` may be a list of dicts (as parsed from YAML) or a list of
    `RegionSpec` instances. Each `RegionSpec` declares a `factory` (FactoryConfig)
    and `nparams` (how many sampled params it consumes).
    """
    region_specs: list[RegionSpec] = []
    for r in regions_raw:
        if isinstance(r, RegionSpec):
            region_specs.append(r)
        else:
            region_specs.append(RegionSpec.model_validate(r))

    return GeometryFactory(region_specs, registry)
