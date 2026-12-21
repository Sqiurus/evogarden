"""Configuration for a hyperparameter search."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import BaseCrossValidator

SearchSpace = Mapping[str, Sequence[object]]
Fitness = Callable[[ArrayLike, ArrayLike], float]


@dataclass(kw_only=True)
class SearchConfig:
    """Validate and store the four components without starting a search.

    The search space maps estimator parameters to candidate values.
    Validation supplies train/test splits, and fitness scores predictions
    against true targets.
    """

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
