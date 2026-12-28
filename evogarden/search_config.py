"""Configure and build a genetic hyperparameter search."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral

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
    genome: object | None = None
    algorithm: object | None = None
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

    population_size: int = field(default=GeneticSearchCV.population_size, init=False)
    generations: int = field(default=GeneticSearchCV.generations, init=False)
    genome: object | None = field(default=None, init=False)
    algorithm: object | None = field(default=None, init=False)

    def with_parameters(
        self, *, population_size: int, generations: int
    ) -> "SearchConfig":
        """Set both positive integer counts for future builds and return self."""
        for name, value in (
            ("population_size", population_size),
            ("generations", generations),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        self.population_size = population_size
        self.generations = generations
        return self

    def with_genome(self, genome: object) -> "SearchConfig":
        """Set the genome for future builds and return this builder."""
        self.genome = genome
        return self

    def with_algorithm(self, algorithm: object) -> "SearchConfig":
        """Set the evolutionary algorithm without changing the genome."""
        self.algorithm = algorithm
        return self

    def build(self, *, random_state: int | None = None) -> GeneticSearchCV:
        """Create a new search with its own copy of the search space.

        The estimator, validation splitter, fitness function, genome and
        algorithm are kept by reference. Replacing a component on the builder
        only affects future builds. The seed is stored without drawing any
        random numbers.
        """
        return GeneticSearchCV(
            estimator=self.estimator,
            search_space=deepcopy(dict(self.search_space)),
            validation=self.validation,
            fitness=self.fitness,
            population_size=self.population_size,
            generations=self.generations,
            genome=self.genome,
            algorithm=self.algorithm,
            random_state=random_state,
        )
