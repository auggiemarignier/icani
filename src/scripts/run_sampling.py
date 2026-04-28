"""Main entry point for sampling IC anisotropy."""

import pickle
from datetime import datetime
from functools import partial

import numpy as np
from raytracer import Ball, BallInShell, CompositeRegion
from sampling.likelihood import GaussianLikelihood
from sampling.priors import CompoundPrior
from sampling.priors.gaussian import GaussianPriorComponentConfig
from sampling.priors.uniform import UniformPriorComponentConfig
from sampling.priors.wrapped import WrappedUniformPriorComponentConfig
from sampling.sampling import MCMCConfig, ptmcmc
from tti.traveltimes.parametrisations import AbsoluteDegreesNoShearParametriser
from tti.traveltimes.paths import calculate_path_direction_vector

from icani.const import IC_RADIUS, PI
from icani.forward import Forward, ForwardState
from icani.hypothesis import Hypothesis
from icani.sampling_result import SamplingResult
from icani.synthetic import create_paths, gaussian_noise

TRUTH = np.array([0.0143, 0.0909, -0.0858, PI, PI / 4])
RNG = np.random.default_rng(1234)
NOISE_LEVEL = 0.009
NORMALISATION = 0.5


def main() -> None:
    """Main sampling script."""
    ic_in, ic_out = create_paths(30.0)
    path_directions = calculate_path_direction_vector(ic_in, ic_out)

    truth_state = ForwardState(
        AbsoluteDegreesNoShearParametriser(),
        partial(CompositeRegion, [Ball(IC_RADIUS)]),
        ic_in,
        path_directions,
        NORMALISATION,
        slice(None),
        slice(None, 0),  # empty slice
    )
    forward = Forward.from_state(truth_state)
    synthetic_data = forward(TRUTH).squeeze()
    synthetic_data += gaussian_noise(RNG, NOISE_LEVEL, synthetic_data.shape)
    inv_covar = np.eye(synthetic_data.size) * 1 / (NOISE_LEVEL**2)

    # BULKIC HYPOTHESIS
    state = ForwardState(  # same as truth but being explicit here
        AbsoluteDegreesNoShearParametriser(),
        partial(CompositeRegion, [Ball(IC_RADIUS)]),
        ic_in,
        path_directions,
        NORMALISATION,
        slice(None),
        slice(None, 0),  # empty slice
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, synthetic_data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(3), inv_covar=np.diag(np.full(3, 0.02)), indices=[0, 1, 2]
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

    # IMIC HYPOTHESIS
    state = ForwardState(
        AbsoluteDegreesNoShearParametriser(),
        partial(BallInShell, radius_outer=IC_RADIUS),
        ic_in,
        path_directions,
        NORMALISATION,
        slice(None, -1),
        slice(-1, None),
    )
    forward = Forward.from_state(state)
    likelihood = GaussianLikelihood(forward, synthetic_data, inv_covar)
    prior = CompoundPrior(
        [
            GaussianPriorComponentConfig(
                mean=np.zeros(6),
                inv_covar=np.diag(np.full(6, 0.02)),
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

    sampling_config = MCMCConfig(nwalkers=50, nsteps=10, parallel=True, progress=True)
    for hypothesis in [bulkic_hypothesis, imic_hypothesis]:
        samples, ln_prob = ptmcmc(
            hypothesis.prior.n,
            hypothesis.likelihood,
            hypothesis.prior,
            RNG,
            sampling_config,
        )
        result = SamplingResult(samples, ln_prob, hypothesis)
        with open(
            f"{hypothesis.name}_result_{datetime.now().strftime('%Y%m%d-%H%M%S')}", "wb"
        ) as f:
            pickle.dump(result, f)


if __name__ == "__main__":
    main()
