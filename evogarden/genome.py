"""DEAP individuals for mixed hyperparameter search spaces."""

from collections.abc import Iterable
from random import Random

from deap import base

from .space import SearchSpace, validate_search_space


class _Score(base.Fitness):
    """DEAP compares scores with higher values ranked first."""

    weights = (1.0,)


class _Individual(dict[str, object]):
    """Estimator parameters with a separate, initially unevaluated DEAP fitness."""

    def __init__(self, params: Iterable[tuple[str, object]]) -> None:
        super().__init__(params)
        self.fitness = _Score()


class DeapGenome:
    """Sample DEAP individuals directly from typed hyperparameter domains."""

    def __init__(
        self, search_space: SearchSpace, *, random_state: int | Random | None = None
    ) -> None:
        validate_search_space(search_space)
        self._rng = (
            random_state if isinstance(random_state, Random) else Random(random_state)
        )
        self._domains = dict(search_space)

    def individual(self) -> _Individual:
        """Draw a DEAP individual ready to pass to set_params(**individual)."""
        return _Individual(
            (name, domain.sample(self._rng)) for name, domain in self._domains.items()
        )
