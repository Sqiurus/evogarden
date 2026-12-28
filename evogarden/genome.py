"""DEAP individuals for mixed hyperparameter search spaces."""

from collections.abc import Iterable

from deap import base

from .space import (
    Boolean,
    Categorical,
    Dimension,
    Integer,
    SearchSpace,
    _SpaceComponent,
)


def _fits_domain(source: Dimension, target: Dimension) -> bool:
    """Check that every value the genome can draw is valid for the operators."""
    if isinstance(source, Categorical):
        return len(source.choices) > 0 and all(
            target.contains(choice) for choice in source.choices
        )
    if isinstance(source, Boolean):
        return target.contains(False) and target.contains(True)
    if isinstance(target, Categorical):
        # Never enumerate an interval larger than the declared candidate list.
        return (
            isinstance(source, Integer)
            and source.high - source.low + 1 <= len(target.choices)
            and all(target.contains(i) for i in range(source.low, source.high + 1))
        )
    return target.contains(source.low) and target.contains(source.high)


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
            target = search_space[name]
            if domain is not target and not _fits_domain(domain, target):
                raise ValueError(
                    f"genome domain for {name!r} must match or be a subset of "
                    "the corresponding search_space domain"
                )

    def individual(self) -> _Individual:
        """Draw a DEAP individual ready to pass to set_params(**individual)."""
        return _Individual(
            (name, domain.sample(self._rng)) for name, domain in self._domains.items()
        )
