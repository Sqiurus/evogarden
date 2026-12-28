"""Integer-index representation of a discrete hyperparameter search space."""

from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from numbers import Integral
from operator import indexOf
from random import Random

from deap import base, tools

SearchSpace = Mapping[str, Sequence[object]]


class _Score(base.Fitness):
    """DEAP compares scores with higher values ranked first."""

    weights = (1.0,)


class _Individual(list[int]):
    """A list of candidate indices with its own unevaluated DEAP fitness."""

    def __init__(self, genes: Iterable[int]) -> None:
        super().__init__(genes)
        self.fitness = _Score()


class DeapGenome:
    """Generate and decode one integer gene per parameter in mapping order."""

    def __init__(
        self, search_space: SearchSpace, *, random_state: int | None = None
    ) -> None:
        if not search_space:
            raise ValueError("search_space must contain at least one parameter")

        self._parameters = dict(search_space)
        rng = Random(random_state)
        self._generators = []
        for name, candidates in self._parameters.items():
            if len(candidates) == 0:
                raise ValueError(f"{name} must have at least one candidate")
            self._generators.append(partial(rng.randrange, len(candidates)))

    def individual(self) -> _Individual:
        """Draw a fresh DEAP individual without evaluating any candidates."""
        return tools.initCycle(_Individual, self._generators)

    def encode(self, params: Mapping[str, object]) -> _Individual:
        """Use the first matching index for each parameter in search space order."""
        if params.keys() != self._parameters.keys():
            raise ValueError("parameter names must match the search space")

        genes = []
        for name, candidates in self._parameters.items():
            try:
                genes.append(indexOf(candidates, params[name]))
            except ValueError as exc:
                raise ValueError(
                    f"unknown candidate for {name}: {params[name]!r}"
                ) from exc
        return _Individual(genes)

    def decode(self, individual: Sequence[int]) -> dict[str, object]:
        """Translate a valid genotype into keyword arguments for set_params."""
        if len(individual) != len(self._parameters):
            raise ValueError(f"expected {len(self._parameters)} genes")

        params = {}
        for (name, candidates), index in zip(self._parameters.items(), individual):
            if (
                isinstance(index, bool)
                or not isinstance(index, Integral)
                or not 0 <= index < len(candidates)
            ):
                raise ValueError(f"invalid candidate index for {name}: {index!r}")
            params[name] = candidates[index]
        return params
