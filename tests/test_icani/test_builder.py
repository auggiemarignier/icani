import icani.config.builder as builder
from icani.config.config import FactoryConfig, RegionSpec


def test_build_callable_and_instantiate():
    calls = []

    def factory_fn(*args, **kwargs):
        calls.append((args, kwargs))
        return ("ok", args, kwargs)

    registry = {"f": factory_fn}
    cfg = FactoryConfig(name="f", args=[1], kwargs={"a": 2})
    call = builder.build_callable(cfg, registry)
    res = call(3, b=4)

    assert res[0] == "ok"
    assert calls[0][0] == (1, 3)
    assert calls[0][1] == {"a": 2, "b": 4}

    # instantiate without variable_params
    inst = builder.instantiate(cfg, registry, None)
    assert inst[0] == "ok"


def test_build_geometry_callable():
    import icani.config.builder as bmod

    def f1(x, y):
        return ("r1", x, y)

    def f2():
        return ("r2",)

    registry = {
        "reg1": f1,
        "reg2": f2,
        "CompositeRegion": (lambda items: ("Composite", items)),
    }
    rs1 = RegionSpec(factory=FactoryConfig(name="reg1"), nparams=2)
    rs2 = RegionSpec(factory=FactoryConfig(name="reg2"), nparams=0)

    geom = bmod.build_geometry_callable([rs1, rs2], registry)
    out = geom(10, 20)

    assert out[0] == "Composite"
    assert out[1][0] == ("r1", 10, 20)
    assert out[1][1] == ("r2",)
