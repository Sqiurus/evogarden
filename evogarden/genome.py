"""DEAP individuals for mixed hyperparameter search spaces."""

from collections.abc import Iterable

from deap import base

from .space import SearchSpace, _SpaceComponent, _domain_is_subset


class _Score(base.Fitness):
    """DEAP compares scores with higher values ranked first."""

    weights = (1.0,)


class _Individual(dict[str, object]):
    """Estimator parameters with a separate, initially unevaluated DEAP fitness."""

    def __init__(self, params: Iterable[tuple[str, object]]) -> None:
        super().__init__(params)
        self.fitness = _Score()


class DeapGenome(_SpaceComponent):
    """Sample DEAP individuals directly from typed hyperparameter domains."""

    def _validate_compatibility(self, search_space: SearchSpace) -> None:
        if self._domains.keys() != search_space.keys():
            raise ValueError("genome parameter names must match the search_space keys")
        for name, domain in self._domains.items():
            if not _domain_is_subset(domain, search_space[name]):
                raise ValueError(
                    f"genome domain for {name!r} must match or be a subset of "
                    "the corresponding search_space domain"
                )

    def individual(self) -> _Individual:
        """Draw a DEAP individual ready to pass to set_params(**individual)."""
        return _Individual(
            (name, domain.sample(self._rng)) for name, domain in self._domains.items()
        )
