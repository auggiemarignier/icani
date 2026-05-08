"""Main entry point for sampling IC anisotropy."""

import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from raytracer import Ball, BallInShell, CompositeRegion, SphericalShell
from sampling.likelihood import GaussianLikelihood
from sampling.priors import CompoundPrior
from sampling.priors.gaussian import GaussianPriorComponentConfig
from sampling.priors.uniform import UniformPriorComponentConfig
from sampling.priors.wrapped import WrappedUniformPriorComponentConfig
from sampling.sampling import MCMCConfig, ptmcmc
from tti.traveltimes.parametrisations import (
    AbsoluteDegreesNoShearParametriser,
    LinearParametriser,
)

from icani.config.builder import build_geometry_callable
from icani.const import IC_RADIUS, PI
from icani.forward import Forward, ForwardState
from icani.hypothesis import Hypothesis
from icani.sampling_result import SamplingResult
from icani.synthetic import create_paths, gaussian_noise

RNG = np.random.default_rng(1234)
NORMALISATION = 0.5
# runtime registry for factories used by the builder
REGISTRY = {
    "Ball": Ball,
    "SphericalShell": SphericalShell,
    "BallInShell": BallInShell,
    "CompositeRegion": CompositeRegion,
}


SYNTHETIC = False


if SYNTHETIC:
    ic_in, ic_out = create_paths(30.0)
    TRUTH = np.array([0.0143, 0.0909, -0.0858, PI, PI / 4])
    NOISE_LEVEL = 0.009
    truth_regions = [{"factory": {"name": "Ball", "args": [IC_RADIUS]}, "nparams": 0}]
    truth_geom = build_geometry_callable(truth_regions, REGISTRY)

    truth_state = ForwardState(
        AbsoluteDegreesNoShearParametriser(),
        truth_geom,
        ic_in,
        ic_out,
        NORMALISATION,
        slice(None),
        slice(None, 0),  # empty slice
    )
    forward = Forward.from_state(truth_state)
    data = forward(TRUTH).squeeze()
    data += gaussian_noise(RNG, NOISE_LEVEL, data.shape)
    inv_covar = np.eye(data.size) * 1 / (NOISE_LEVEL**2)
else:
    data_file = "data/brett2024_ic_traveltimes.parquet"
    df = pd.read_parquet(data_file)
    ic_in = np.stack(df.in_location.values)
    ic_out = np.stack(df.out_location.values)
    data = (df.delta_t / df.inner_core_travel_time).values
    #  The noise levels for each reference phase are given in seconds, so we need to convert them to fractional traveltime perturbations by dividing by the inner core travel time.
    # In principle this gives a different sigma for each observation.
    noise_levels: dict[str, float] = {
        "ab": 0.95,
        "bc": 0.63,
        "cd": 0.29,
        "df": 0.95,
    }
    sigma = (
        df["reference_phase"].map(noise_levels) / df["inner_core_travel_time"]
    ).values
    inv_covar = 1 / sigma**2


class NoAnglesParametriser(LinearParametriser):
    """Only P Love Parameters."""

    n_model_params_per_segment = 3

    transformation = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        dtype=float,
    )


def main() -> None:
    """Main sampling script."""

    # BULKIC HYPOTHESIS
    bulk_regions = [{"factory": {"name": "Ball", "args": [IC_RADIUS]}, "nparams": 0}]
    bulk_geom = build_geometry_callable(bulk_regions, REGISTRY)
    state = ForwardState(
        AbsoluteDegreesNoShearParametriser(),
        bulk_geom,
        ic_in,
        ic_out,
        NORMALISATION,
        slice(None),
        slice(None, 0),  # empty slice
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(3),
                inv_covar=np.diag(np.full(3, 100.0)),
                indices=[0, 1, 2],
            ).to_prior_component(),  # A, C, F
            WrappedUniformPriorComponentConfig(
                lower_bounds=[-180.0], upper_bounds=[180.0], indices=[3]
            ).to_prior_component(),  # eta1
            UniformPriorComponentConfig(
                lower_bounds=[0.0], upper_bounds=[90.0], indices=[4]
            ).to_prior_component(),  # eta2
        ]
    )
    bulkic_hypothesis = Hypothesis("bulkic", state, likelihood, prior)

    # BULKIC TI HYPOTHESIS
    state = ForwardState(
        NoAnglesParametriser(),
        bulk_geom,
        ic_in,
        ic_out,
        NORMALISATION,
        slice(None),
        slice(None, 0),  # empty slice
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(3),
                inv_covar=np.diag(np.full(3, 100.0)),
                indices=[0, 1, 2],
            ).to_prior_component(),  # A, C, F
        ]
    )
    bulkic_ti_hypothesis = Hypothesis("bulkic_ti", state, likelihood, prior)

    # IMIC HYPOTHESIS: BallInShell with outer radius set to IC_RADIUS
    imic_regions = [
        {
            "factory": {"name": "BallInShell", "kwargs": {"radius_outer": IC_RADIUS}},
            "nparams": 1,
        }
    ]
    imic_geom = build_geometry_callable(imic_regions, REGISTRY)

    state = ForwardState(
        AbsoluteDegreesNoShearParametriser(),
        imic_geom,
        ic_in,
        ic_out,
        NORMALISATION,
        slice(None, -1),
        slice(-1, None),
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(6),
                inv_covar=np.diag(np.full(6, 100.0)),
                indices=[0, 1, 2, 3, 4, 5],
            ).to_prior_component(),  # A1, A2, C1, C2, F1, F2
            WrappedUniformPriorComponentConfig(
                lower_bounds=[-180.0, -180.0],
                upper_bounds=[180.0, 180.0],
                indices=[6, 7],
            ).to_prior_component(),  # eta11, eta12
            UniformPriorComponentConfig(
                lower_bounds=[0.0, 0.0, 0.0],
                upper_bounds=[90.0, 90.0, IC_RADIUS],
                indices=[8, 9, 10],
            ).to_prior_component(),  # eta21, eta22, imic_r
        ]
    )
    imic_hypothesis = Hypothesis("imic_r", state, likelihood, prior)

    # IMIC TI HYPOTHESIS
    state = ForwardState(
        NoAnglesParametriser(),
        imic_geom,
        ic_in,
        ic_out,
        NORMALISATION,
        slice(None, -1),
        slice(-1, None),
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(6),
                inv_covar=np.diag(np.full(6, 100.0)),
                indices=[0, 1, 2, 3, 4, 5],
            ).to_prior_component(),  # A1, A2, C1, C2, F1, F2
            UniformPriorComponentConfig(
                lower_bounds=[0.0],
                upper_bounds=[IC_RADIUS],
                indices=[6],
            ).to_prior_component(),  # imic_r
        ]
    )
    imic_ti_hypothesis = Hypothesis("imic_r_ti", state, likelihood, prior)

    output_dir = (
        Path()
        / "outputs"
        / ("synthetic" if SYNTHETIC else "real")
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    sampling_config = MCMCConfig(
        nwalkers=2 * os.cpu_count(), nsteps=50_000, parallel=True, progress=True
    )
    for hypothesis in [
        bulkic_hypothesis,
        imic_hypothesis,
        bulkic_ti_hypothesis,
        imic_ti_hypothesis,
    ]:
        try:
            samples, ln_prob = ptmcmc(
                hypothesis.prior.n,
                hypothesis.likelihood,
                hypothesis.prior,
                RNG,
                sampling_config,
            )
            result = SamplingResult(samples, ln_prob, hypothesis)
            with open(
                output_dir / f"{hypothesis.name}_result.pkl",
                "wb",
            ) as f:
                pickle.dump(result, f)
        except Exception as e:
            print(f"Hypothesis {hypothesis.name} failed")
            print(e)
            continue


if __name__ == "__main__":
    main()
