"""Configure and build a genetic hyperparameter search."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass

from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import BaseCrossValidator

SearchSpace = Mapping[str, Sequence[object]]
Fitness = Callable[[ArrayLike, ArrayLike], float]


@dataclass(kw_only=True, eq=False, repr=False)
class _SearchComponents:
    """Fields and validation shared by the builder and the search."""

    estimator: BaseEstimator
    search_space: SearchSpace
    validation: BaseCrossValidator
    fitness: Fitness

    def __post_init__(self) -> None:
        if self.estimator is None:
            raise ValueError("estimator must not be None")
        if self.search_space is None:
            raise ValueError("search_space must not be None")
        if not self.search_space:
            raise ValueError("search_space must contain at least one parameter")
        if self.validation is None:
            raise ValueError("validation must not be None")
        if self.fitness is None:
            raise ValueError("fitness must not be None")


@dataclass(kw_only=True, eq=False, repr=False)
class GeneticSearchCV(_SearchComponents, BaseEstimator):
    """Configure a genetic search with cross-validation.

    The evolutionary defaults are population_size=8 and generations=5.
    Construction does not fit the estimator or score candidates.
    """

    population_size: int = 8
    generations: int = 5
    constraints: Sequence[Callable[..., object]] = ()
    callbacks: Sequence[Callable[..., object]] = ()
    random_state: int | None = None


@dataclass(kw_only=True)
class SearchConfig(_SearchComponents):
    """Validate and store the four components without starting a search.

    The search space maps estimator parameters to candidate values.
    Validation supplies train/test splits, and fitness scores predictions
    against true targets.
    """

    def build(self, *, random_state: int | None = None) -> GeneticSearchCV:
        """Create a new search with its own copy of the search space.

        The estimator, validation splitter and fitness function are kept by
        reference. The seed is stored without drawing any random numbers.
        """
        return GeneticSearchCV(
            estimator=self.estimator,
            search_space=deepcopy(dict(self.search_space)),
            validation=self.validation,
            fitness=self.fitness,
            random_state=random_state,
        )
