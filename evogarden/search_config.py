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
    """Collect the four components of a hyperparameter search.

    The search space maps estimator parameters to candidate values.
    Validation supplies train/test splits, and fitness scores predictions
    against true targets.
    """

    estimator: BaseEstimator
    search_space: SearchSpace
    validation: BaseCrossValidator
    fitness: Fitness
