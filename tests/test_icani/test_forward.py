import multiprocessing

import numpy as np
import pytest

from icani import forward as forward_mod
from icani._types import seven_arrays


class Region:
    def ray_distances_per_region(
        self, origin: np.ndarray, direction: np.ndarray
    ) -> np.ndarray:
        # return shape (npaths, nsegments)
        return np.array([[2.0, 3.0], [4.0, 6.0]])


class Param:
    def to_parameters(self, m: np.ndarray) -> seven_arrays:
        return (
            np.empty(1),
            np.empty(1),
            np.empty(1),
            np.empty(1),
            np.empty(1),
            np.empty(1),
            np.empty(1),
        )


class PickleLogger(Param):
    """Object that logs when it is pickled/unpickled."""

    def __init__(self, log_path: str):
        self.log_path = str(log_path)

    def __getstate__(self):
        # called in the process doing the pickling
        with open(self.log_path, "a") as f:
            f.write("getstate\n")
        return {"log_path": self.log_path}

    def __setstate__(self, state):
        # called in the process doing the unpickling
        self.log_path = state["log_path"]
        with open(self.log_path, "a") as f:
            f.write("setstate\n")


def init_worker(state):
    # Rebuild the Forward in the worker from the provided state
    global WORKER_FORWARD
    WORKER_FORWARD = forward_mod.Forward.from_state(state)


def worker_task(_):
    # trivial use of WORKER_FORWARD to ensure initializer ran
    return 0 if "WORKER_FORWARD" in globals() else 1


@pytest.mark.parametrize("n_workers,n_tasks", [(3, 20)])
def test_state_not_copied_per_task(tmp_path, n_workers, n_tasks):
    """Ensure the `state` is not copied for every task but only per worker.

    The test logs pickle/unpickle events to a temporary file. If the state
    were copied per task we would see many unpickles; correct behaviour is
    to see an unpickle per worker (from the pool initializer).
    """

    log_file = tmp_path / "pickle_log.txt"
    # ensure file exists
    log_file.write_text("")

    # Create a PickleLogger to embed in the state so we can count pickling
    logger = PickleLogger(str(log_file))

    # Build a minimal ForwardState. Use small arrays and simple slices.
    state = forward_mod.ForwardState(
        parametriser=logger,
        geometry_factory=Region,
        ic_in=np.zeros((1, 3)),
        ic_out=np.zeros((1, 3)),
        normalisation=1.0,
        tti_param_slice=slice(0, 1),
        geometry_param_slice=slice(1, 2),
    )

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(
        processes=n_workers, initializer=init_worker, initargs=(state,)
    ) as pool:
        results = pool.map(worker_task, range(n_tasks))
        assert all(r == 0 for r in results)

    # Read the log and count 'setstate' entries (unpickles in workers)
    log_lines = log_file.read_text().splitlines()
    setstate_count = sum(1 for line in log_lines if line.strip() == "setstate")

    # We expect the state to be unpickled a small number of times (once per
    # worker at most). Allow for platforms where fewer worker processes are
    # created; ensure it's not unpickled per-task.
    assert 1 <= setstate_count <= n_workers, (
        f"state was unpickled {setstate_count} times; expected between 1 and {n_workers}"
    )


def test_lonlatrad_to_xyz_basic():
    pts = np.array(
        [
            [0.0, 0.0, 1.0],  # lon=0, lat=0 -> x=1
            [90.0, 0.0, 1.0],  # lon=90 -> y=1
            [0.0, 90.0, 1.0],  # lat=90 -> z=1
        ]
    )

    xyz = forward_mod.lonlatrad_to_xyz(pts)
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(xyz, expected, atol=1e-7)


def test_determine_weights_simple():
    ic_in = np.zeros((2, 3))
    path_dirs = np.zeros((2, 3))
    weights = forward_mod.determine_weights(Region(), ic_in, path_dirs)

    # Expected: for first path weights [2/5,3/5], second [4/10,6/10]
    expected = np.array([[[2.0 / 5.0, 4.0 / 10.0], [3.0 / 5.0, 6.0 / 10.0]]])
    np.testing.assert_allclose(weights, expected)


def test__calculate_dt_uses_parametriser_and_helpers(monkeypatch):
    calls = {}

    class LocalParam(Param):
        def to_parameters(self, m: np.ndarray) -> seven_arrays:
            calls["tti_params"] = np.asarray(m)
            return super().to_parameters(m)

    def fake_ttitv(A, C, F, L, N, eta1, eta2):
        calls["ttitv_args"] = (A, C, F, L, N, eta1, eta2)
        return "DUMMY_D"

    def fake_calc(path_dirs, D, normalisation):
        calls["calc_args"] = (np.asarray(path_dirs).shape, D, normalisation)
        return np.array([0.5])

    monkeypatch.setattr(forward_mod, "ttitv", fake_ttitv)
    monkeypatch.setattr(forward_mod, "calculate_relative_traveltime_voigt", fake_calc)

    tti_params = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    path_dirs = np.zeros((1, 3))
    out = forward_mod._calculate_dt(tti_params, LocalParam(), path_dirs, 2.0)

    assert isinstance(out, np.ndarray)
    assert out.shape == (1,)
    assert out[0] == 0.5
    assert "tti_params" in calls and "ttitv_args" in calls and "calc_args" in calls


def test__calculate_geometry_weights_valid_and_invalid():
    # geometry_params: first valid, second raises ValueError
    def good_factory(*params):
        return Region()

    def bad_factory(*params):
        raise ValueError("bad params")

    def factory_switch(*args):
        return good_factory() if args[0] == 0 else bad_factory()

    geometry_params = np.array([[0], [1]])
    weights_shape = (2, 2, 2)
    ic_in = np.zeros((2, 3))
    path_dirs = np.zeros((2, 3))

    weights, invalid = forward_mod._calculate_geometry_weights(
        geometry_params, factory_switch, weights_shape, ic_in, path_dirs
    )

    # first batch valid -> weights non-zero; second invalid -> invalid True
    assert invalid.tolist() == [False, True]
    assert weights.shape == weights_shape
    # expected weights for top-level Region: segments x paths
    expected = np.array([[0.4, 0.4], [0.6, 0.6]])
    assert np.allclose(weights[0], expected)


def test_forward_call_single_batch_monoparam(monkeypatch):
    """Test Forward.__call__ returns weighted dt when geometry valid."""

    def geometry_factory_ok(param):
        return Region()

    # make _calculate_dt return a known dt for the batch
    def fake_calc_dt(tti_params, parametriser, path_dirs, normalisation):
        # batch size = tti_params.shape[0]
        b = np.atleast_2d(tti_params).shape[0]
        # shape (batch, cells, paths) => (b,2,2) to match Region's 2 segments
        return np.tile(np.array([[[10.0, 20.0], [30.0, 40.0]]]), (b, 1, 1))

    monkeypatch.setattr(forward_mod, "_calculate_dt", fake_calc_dt)

    state = forward_mod.ForwardState(
        parametriser=Param(),
        geometry_factory=geometry_factory_ok,
        ic_in=np.zeros((2, 3)),
        ic_out=np.zeros((2, 3)),
        normalisation=1.0,
        tti_param_slice=slice(0, 1),
        geometry_param_slice=slice(1, 2),
    )

    f = forward_mod.Forward.from_state(state)

    model = np.array([[0.0, 0.0]])  # one batch, two params (tti, geometry)
    out = f(model)

    # Expect shape (1,2) and values equal to weighted sum over two segments
    assert out.shape == (1, 2)
    np.testing.assert_allclose(out, np.array([[22.0, 32.0]]))


def test_forward_call_marks_invalid_batches(monkeypatch):
    """When geometry factory raises, corresponding outputs become inf."""

    def factory_switch(param):
        if param == 0:
            return Region()
        raise ValueError("bad")

    def fake_calc_dt(tti_params, parametriser, path_dirs, normalisation):
        b = np.atleast_2d(tti_params).shape[0]
        # match Region's two segments but identical per-segment dt so output simplifies
        return np.tile(np.array([[[1.0, 2.0], [1.0, 2.0]]]), (b, 1, 1))

    monkeypatch.setattr(forward_mod, "_calculate_dt", fake_calc_dt)

    state = forward_mod.ForwardState(
        parametriser=Param(),
        geometry_factory=factory_switch,
        ic_in=np.zeros((2, 3)),
        ic_out=np.zeros((2, 3)),
        normalisation=1.0,
        tti_param_slice=slice(0, 1),
        geometry_param_slice=slice(1, 2),
    )

    f = forward_mod.Forward.from_state(state)

    # two batches: first valid (geometry param 0), second invalid (geometry param 1)
    model = np.array([[0.0, 0.0], [0.0, 1.0]])
    out = f(model)

    # first row numeric, second row all inf
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out[0], np.array([1.0, 2.0]))
    assert np.all(np.isinf(out[1]))


def test_forward_empty_geometry_slice_precompute(monkeypatch):
    """When `geometry_param_slice` is empty, weights are precomputed and used."""

    def fake_calc_dt(tti_params, parametriser, path_dirs, normalisation):
        b = np.atleast_2d(tti_params).shape[0]
        return np.tile(np.array([[[10.0, 20.0], [30.0, 40.0]]]), (b, 1, 1))

    monkeypatch.setattr(forward_mod, "_calculate_dt", fake_calc_dt)

    # Use `Region` as a no-arg geometry factory; empty slice indicates no geometry params
    state = forward_mod.ForwardState(
        parametriser=Param(),
        geometry_factory=Region,
        ic_in=np.zeros((2, 3)),
        ic_out=np.zeros((2, 3)),
        normalisation=1.0,
        tti_param_slice=slice(0, 1),
        geometry_param_slice=slice(None, 0),
    )

    f = forward_mod.Forward.from_state(state)

    # internal static weights should have been computed
    assert getattr(f, "_static_weights", None) is not None

    # Model only contains TTI params (no geometry params)
    model = np.array([[0.0], [0.0]])
    out = f(model)

    # Expect the tiled weighted sum across both batches
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, np.array([[22.0, 32.0], [22.0, 32.0]]))
