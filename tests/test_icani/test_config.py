import pytest
import yaml

from icani.config.config import (
    FactoryConfig,
    ForwardModelConfig,
    RegionSpec,
    _parse_slice,
)


def test_parse_slice_various_inputs():
    assert _parse_slice(slice(None)) == slice(None)
    assert _parse_slice(":") == slice(None)
    assert _parse_slice("") == slice(None)
    assert _parse_slice("1:5") == slice(1, 5, None)
    assert _parse_slice("1:5:2") == slice(1, 5, 2)
    assert _parse_slice([1, 5, 2]) == slice(1, 5, 2)
    assert _parse_slice((2, 4)) == slice(2, 4, None)

    with pytest.raises(TypeError):
        _parse_slice(5)


def test_forward_model_config_validates_slices():
    p = FactoryConfig(name="X")
    r = RegionSpec(factory=p, nparams=0)
    fm = ForwardModelConfig(
        parametriser=p, regions=[r], tti_param_slice=":", geometry_param_slice=[0, 10]
    )

    assert fm.tti_param_slice == slice(None)
    assert fm.geometry_param_slice == slice(0, 10, None)


def test_forward_model_config_from_yaml():
    sample = """
parametriser:
  name: P
regions:
  - factory:
      name: reg1
    nparams: 2
  - factory:
      name: reg2
    nparams: 0
tti_param_slice: ":"
geometry_param_slice: [0, 2]
"""

    data = yaml.safe_load(sample)
    fm = ForwardModelConfig.model_validate(data)

    assert fm.parametriser.name == "P"
    assert len(fm.regions) == 2
    assert fm.tti_param_slice == slice(None)
    assert fm.geometry_param_slice == slice(0, 2, None)
