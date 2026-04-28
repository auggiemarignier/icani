"""Defining a hypothesis object."""

from dataclasses import dataclass

from sampling.likelihood import LikelihoodBase
from sampling.priors import CompoundPrior, PriorFunction

from .forward import ForwardState


@dataclass(frozen=True)
class Hypothesis:
    """Container for a hypothesis."""

    name: str
    forward_state: ForwardState
    likelihood: LikelihoodBase
    prior: CompoundPrior | PriorFunction
