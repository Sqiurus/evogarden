"""DEAP-compatible genetic operators for typed hyperparameter spaces."""

from collections.abc import Sequence
from copy import copy, deepcopy
from math import isnan, log
from types import FunctionType
from typing import TypeVar

from deap import tools

from .space import (
    Boolean,
    Dimension,
    Integer,
    LogReal,
    Real,
    _SpaceComponent,
    _is_integer,
    _validate_probability,
)

_IndividualT = TypeVar("_IndividualT", bound=dict[str, object])


class GeneticOperators(_SpaceComponent):
    """Apply genetic operators to dictionaries of estimator parameters."""

    def select(
        self, population: Sequence[_IndividualT], k: int, tournsize: int = 3
    ) -> list[_IndividualT]:
        """Select k evaluated parents by tournament, with replacement."""
        if not _is_integer(k) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not _is_integer(tournsize) or tournsize < 1:
            raise ValueError("tournsize must be a positive integer")
        if k == 0:
            return []
        if not isinstance(population, Sequence) or not population:
            raise ValueError("population must be a non-empty sequence")
        for individual in population:
            self._validate_individual(individual)
            fitness = getattr(individual, "fitness", None)
            if not getattr(fitness, "valid", False) or any(map(isnan, fitness.values)):
                raise ValueError("fitness must be valid and contain no NaN values")

        # DEAP delegates the draws inside each tournament to selRandom.
        draw = self._local_operator(tools.selRandom)
        tournament = self._local_operator(tools.selTournament, selRandom=draw)
        return tournament(population, k, tournsize)

    def reproduce(
        self, parent1: _IndividualT, parent2: _IndividualT, indpb: float = 0.5
    ) -> tuple[_IndividualT, _IndividualT]:
        """Swap each gene with probability indpb and return two independent children."""
        _validate_probability("indpb", indpb)
        self._validate_individual(parent1)
        self._validate_individual(parent2)

        # cxUniform works in place by position. Align both lists by parameter name.
        left = [parent1[name] for name in self._domains]
        right = [parent2[name] for name in self._domains]
        crossover = self._local_operator(tools.cxUniform)
        crossover(left, right, indpb)
        return self._child(parent1, left), self._child(parent2, right)

    def _child(self, parent: _IndividualT, genes: list[object]) -> _IndividualT:
        """Preserve the parent's type and isolate genes inherited from either parent."""
        inherited = copy(parent)
        inherited.update(zip(self._domains, genes))
        child = deepcopy(inherited)
        # Estimators can interpret 1 as a count and 1.0 as a fraction.
        if hasattr(child, "fitness") and any(
            type(parent[name]) is not type(gene) or parent[name] != gene
            for name, gene in inherited.items()
        ):
            del child.fitness.values
        return child

    def mutate(
        self, individual: _IndividualT, indpb: float | None = None
    ) -> tuple[_IndividualT]:
        """Mutate in place, selecting one gene on average by default."""
        if indpb is None:
            indpb = 1 / len(self._domains)
        _validate_probability("indpb", indpb)
        self._validate_individual(individual)

        changed = False
        for name, domain in self._domains.items():
            original = individual[name]
            value = self._mutate_value(domain, original, indpb)
            if value is not original and value != original:
                individual[name] = value
                changed = True
        if changed and hasattr(individual, "fitness"):
            del individual.fitness.values
        return (individual,)

    def _mutate_value(self, domain: Dimension, value: object, indpb: float) -> object:
        # DEAP draws the mutation decision itself for booleans and reals.
        if isinstance(domain, Boolean):
            flip = self._local_operator(tools.mutFlipBit)
            (bits,) = flip([value], indpb)
            return bits[0]
        if isinstance(domain, Real):
            return self._gaussian_step(value, domain, indpb)

        if self._rng.random() >= indpb:
            return value
        if isinstance(domain, Integer):
            # Reject outward steps to keep transitions symmetric.
            proposal = int(value) + self._rng.choice((-1, 1))
            return proposal if domain.low <= proposal <= domain.high else value

        alternatives = [choice for choice in domain.choices if choice != value]
        return deepcopy(self._rng.choice(alternatives)) if alternatives else value

    def _gaussian_step(self, value: float, domain: Real, indpb: float) -> float:
        """Apply DEAP's Gaussian mutation and reflect at the unit interval bounds."""
        low, high, x = domain.low, domain.high, value
        logarithmic = isinstance(domain, LogReal)
        if logarithmic:
            low, high, x = log(low), log(high), log(x)
        width = high - low
        position = (x - low) / width
        gaussian = self._local_operator(tools.mutGaussian)
        (mutant,) = gaussian([position], mu=0.0, sigma=0.1, indpb=indpb)
        if mutant[0] == position:
            return value  # Avoid rounding changes to an unmutated gene.
        # Fold each period of length two back into the unit interval.
        position = mutant[0] % 2
        reflected = min(position, 2 - position)
        result = min(high, low + width * reflected)
        return domain._exp(result) if logarithmic else result

    def _validate_individual(self, individual: dict[str, object]) -> None:
        """Check all genes before making changes or drawing random numbers."""
        names = self._domains.keys()
        if not isinstance(individual, dict) or individual.keys() != names:
            raise ValueError("parameter names must match the search space")
        for name, domain in self._domains.items():
            value = individual[name]
            if not domain.contains(value):
                raise ValueError(f"invalid value for {name}: {value!r}")

    def _local_operator(self, operator: FunctionType, **helpers) -> FunctionType:
        """Give a DEAP operator a private random stream without changing its module."""
        # DEAP 1.4 reads the global random module. Keep these temporary functions
        # off the instance so the operators remain pickleable.
        namespace = {**operator.__globals__, "random": self._rng, **helpers}
        return FunctionType(
            operator.__code__,
            namespace,
            operator.__name__,
            operator.__defaults__,
            operator.__closure__,
        )
