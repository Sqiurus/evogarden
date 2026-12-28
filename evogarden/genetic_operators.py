"""DEAP-compatible genetic operators for typed hyperparameter spaces."""

from collections.abc import Sequence
from copy import copy, deepcopy
from math import isnan, log
from numbers import Integral, Real as RealNumber
from random import Random
from types import FunctionType
from typing import TypeVar

from deap import tools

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

_IndividualT = TypeVar("_IndividualT", bound=dict[str, object])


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

    def select(
        self, population: Sequence[_IndividualT], k: int, tournsize: int = 3
    ) -> list[_IndividualT]:
        """Select k parent references by tournament, sampling with replacement.

        Each tournament returns the best DEAP fitness among tournsize draws.
        An individual may win more than once. All candidates must be evaluated.
        """
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if (
            isinstance(tournsize, bool)
            or not isinstance(tournsize, Integral)
            or tournsize < 1
        ):
            raise ValueError("tournsize must be a positive integer")
        if k == 0:
            return []
        if not isinstance(population, Sequence) or not population:
            raise ValueError("population must be a non-empty sequence")
        for individual in population:
            self._validate_individual(individual)
            fitness = getattr(individual, "fitness", None)
            if not getattr(fitness, "valid", False) or any(
                isnan(value) for value in fitness.values
            ):
                raise ValueError("fitness must be valid and contain no NaN values")

        # DEAP delegates the draws inside each tournament to selRandom.
        tournament = self._local_operator(
            tools.selTournament, selRandom=self._local_operator(tools.selRandom)
        )
        return tournament(population, k, tournsize)

    def reproduce(
        self, parent1: _IndividualT, parent2: _IndividualT, indpb: float = 0.5
    ) -> tuple[_IndividualT, _IndividualT]:
        """Return two independent children without altering either parent.

        Uniform crossover exchanges each named parameter with probability indpb.
        Only children whose parameters change need their fitness reevaluated.
        """
        self._validate_indpb(indpb)
        self._validate_individual(parent1)
        self._validate_individual(parent2)

        # cxUniform works in place by position. Align both lists by parameter name.
        left = [parent1[name] for name in self._domains]
        right = [parent2[name] for name in self._domains]
        crossover = self._local_operator(tools.cxUniform)
        left, right = crossover(left, right, indpb)
        return self._child(parent1, left), self._child(parent2, right)

    def _child(self, parent: _IndividualT, genes: list[object]) -> _IndividualT:
        """Copy each child separately, including its fitness and mutable genes."""
        child = copy(parent)
        child.update(zip(self._domains, genes))
        child = deepcopy(child)
        # Estimators can interpret 1 as a count and 1.0 as a fraction.
        if hasattr(child, "fitness") and any(
            type(parent[name]) is not type(gene) or parent[name] != gene
            for name, gene in zip(self._domains, genes)
        ):
            del child.fitness.values
        return child

    def mutate(
        self, individual: _IndividualT, indpb: float | None = None
    ) -> tuple[_IndividualT]:
        """Mutate in place and return DEAP's one-element offspring tuple.

        Each parameter is selected independently with probability indpb,
        defaulting to the reciprocal of the number of parameters.
        """
        if indpb is None:
            indpb = 1 / len(self._domains)
        self._validate_indpb(indpb)
        self._validate_individual(individual)

        changed = False
        for name, domain in self._domains.items():
            value = self._mutate_value(domain, individual[name], indpb)
            if value is not individual[name] and value != individual[name]:
                individual[name] = value
                changed = True
        if changed and hasattr(individual, "fitness"):
            del individual.fitness.values
        return (individual,)

    def _local_operator(self, operator: FunctionType, **helpers) -> FunctionType:
        """Run DEAP's Python code with this search's random generator.

        DEAP 1.4 uses module-level random and accepts no RNG argument. Give the
        function a private namespace so concurrent searches leave DEAP and the
        global random stream untouched. Keep these functions off the instance
        so the search remains pickleable.
        """
        return FunctionType(
            operator.__code__,
            {**operator.__globals__, "random": self._rng, **helpers},
            operator.__name__,
            operator.__defaults__,
            operator.__closure__,
        )

    @staticmethod
    def _validate_indpb(indpb: float) -> None:
        if (
            isinstance(indpb, bool)
            or not isinstance(indpb, RealNumber)
            or not 0 <= indpb <= 1
        ):
            raise ValueError("indpb must be a probability between 0 and 1")

    def _validate_individual(self, individual: dict[str, object]) -> None:
        """Check all genes before making changes or drawing random numbers."""
        if (
            not isinstance(individual, dict)
            or individual.keys() != self._domains.keys()
        ):
            raise ValueError("parameter names must match the search space")
        for name, domain in self._domains.items():
            if not domain.contains(individual[name]):
                raise ValueError(f"invalid value for {name}: {individual[name]!r}")

    def _mutate_value(self, domain: Dimension, value: object, indpb: float) -> object:
        match domain:
            case Boolean():
                flip = self._local_operator(tools.mutFlipBit)
                (bits,) = flip([value], indpb)
                return bits[0]
            case Real():
                return self._gaussian_step(value, domain, indpb)
            case _ if self._rng.random() >= indpb:
                return value
            case Categorical(choices=choices):
                alternatives = [choice for choice in choices if choice != value]
                if not alternatives:
                    return value
                return deepcopy(self._rng.choice(alternatives))
            case Integer(low=low, high=high):
                # Reject outward steps to keep neighboring transitions symmetric.
                proposal = int(value) + self._rng.choice((-1, 1))
                return proposal if low <= proposal <= high else value

    def _gaussian_step(self, value: float, domain: Real, indpb: float) -> float:
        """Apply DEAP's Gaussian mutation and reflect at the unit interval bounds."""
        low, high, x = domain.low, domain.high, value
        if isinstance(domain, LogReal):
            low, high, x = log(low), log(high), log(x)
        width = high - low
        position = (x - low) / width
        gaussian = self._local_operator(tools.mutGaussian)
        (mutant,) = gaussian([position], mu=0.0, sigma=0.1, indpb=indpb)
        if mutant[0] == position:
            return value  # Avoid rounding changes to an unmutated gene.
        position = mutant[0] % 2
        result = min(high, low + width * min(position, 2 - position))
        return domain._exp(result) if isinstance(domain, LogReal) else result
