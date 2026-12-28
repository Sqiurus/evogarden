"""DEAP-compatible genetic operators for typed hyperparameter spaces."""

from copy import deepcopy
from math import log
from numbers import Real as RealNumber
from random import Random

from .space import (
    Boolean,
    Categorical,
    Dimension,
    Integer,
    LogReal,
    Real,
    SearchSpace,
    validate_search_space,
)


class GeneticOperators:
    """Apply genetic operators to dictionaries of estimator parameters."""

    def __init__(
        self, search_space: SearchSpace, *, random_state: int | Random | None = None
    ) -> None:
        validate_search_space(search_space)
        self._domains = dict(search_space)
        self._rng = (
            random_state if isinstance(random_state, Random) else Random(random_state)
        )

    def mutate(
        self, individual: dict[str, object], indpb: float | None = None
    ) -> tuple[dict[str, object]]:
        """Mutate in place and return DEAP's one-element offspring tuple.

        Each parameter is selected independently with probability indpb,
        defaulting to the reciprocal of the number of parameters.
        """
        if indpb is None:
            indpb = 1 / len(self._domains)
        if (
            isinstance(indpb, bool)
            or not isinstance(indpb, RealNumber)
            or not 0 <= indpb <= 1
        ):
            raise ValueError("indpb must be a probability between 0 and 1")

        # Validate all parameters before making changes or drawing random numbers.
        if (
            not isinstance(individual, dict)
            or individual.keys() != self._domains.keys()
        ):
            raise ValueError("parameter names must match the search space")
        for name, domain in self._domains.items():
            if not domain.contains(individual[name]):
                raise ValueError(f"invalid value for {name}: {individual[name]!r}")

        changed = False
        for name, domain in self._domains.items():
            if self._rng.random() < indpb:
                value = self._mutate_value(domain, individual[name])
                if value != individual[name]:
                    individual[name] = value
                    changed = True
        if changed and hasattr(individual, "fitness"):
            del individual.fitness.values
        return (individual,)

    def _mutate_value(self, domain: Dimension, value: object) -> object:
        match domain:
            case Categorical(choices=choices):
                alternatives = [choice for choice in choices if choice != value]
                if not alternatives:
                    return value
                return deepcopy(self._rng.choice(alternatives))
            case Boolean():
                return not value
            case Integer(low=low, high=high):
                # Reject outward steps to keep neighboring transitions symmetric.
                proposal = int(value) + self._rng.choice((-1, 1))
                return proposal if low <= proposal <= high else value
            case LogReal(low=low, high=high):
                step = self._gaussian_step(log(value), log(low), log(high))
                return domain._exp(step)
            case Real(low=low, high=high):
                return self._gaussian_step(value, low, high)

    def _gaussian_step(self, value: float, low: float, high: float) -> float:
        """Reflect a Gaussian step at both bounds without piling up at the edges."""
        width = high - low
        position = ((value - low) / width + self._rng.gauss(0, 0.1)) % 2
        return min(high, low + width * min(position, 2 - position))
