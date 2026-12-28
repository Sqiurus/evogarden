"""Configure and build a genetic hyperparameter search."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from random import Random

from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import BaseCrossValidator

from .genetic_operators import GeneticOperators
from .genome import DeapGenome
from .space import (
    SearchSpace,
    _is_integer,
    _validate_probability,
    validate_search_space,
)

Fitness = Callable[[ArrayLike, ArrayLike], float]
Hook = Callable[..., object]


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
        validate_search_space(self.search_space)
        if self.validation is None:
            raise ValueError("validation must not be None")
        if self.fitness is None:
            raise ValueError("fitness must not be None")


@dataclass(kw_only=True, eq=False, repr=False)
class GeneticSearchCV(_SearchComponents, BaseEstimator):
    """A genetic search with its own operators and random stream."""

    population_size: int = 8
    generations: int = 5
    genome: object | None = None
    algorithm: object | None = None
    constraints: Sequence[Hook] = ()
    callbacks: Sequence[Hook] = ()
    random_state: int | None = None
    operators: GeneticOperators = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._configure_operators()
        self._resolve_genome()

    def _configure_operators(self) -> None:
        """Share one local random stream across sampling and variation."""
        self._rng = Random(self.random_state)
        self.operators = GeneticOperators(self.search_space, random_state=self._rng)

    def _resolve_genome(self) -> None:
        self._automatic_genome = self.genome is None
        if self._automatic_genome:
            self.genome = DeapGenome(self.search_space, random_state=self._rng)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Keep the automatic choice when scikit-learn clones this search."""
        params = super().get_params(deep=deep)
        if self._automatic_genome:
            params["genome"] = None
        return params

    def set_params(self, **params) -> "GeneticSearchCV":
        """Keep the operators and automatic genome in sync with the search."""
        if "search_space" in params:
            validate_search_space(params["search_space"])
        refresh = "search_space" in params or "random_state" in params
        if self._automatic_genome and refresh:
            params.setdefault("genome", None)
        super().set_params(**params)
        if refresh:
            self._configure_operators()
        if "genome" in params:
            self._resolve_genome()
        return self


@dataclass(kw_only=True)
class SearchConfig(_SearchComponents):
    """Configure a search without fitting models or evaluating candidates."""

    population_size: int = field(default=GeneticSearchCV.population_size, init=False)
    generations: int = field(default=GeneticSearchCV.generations, init=False)
    genome: object | None = field(default=None, init=False)
    algorithm: object | None = field(default=None, init=False)
    constraints: tuple[Hook, ...] = field(default=(), init=False)
    callbacks: tuple[Hook, ...] = field(default=(), init=False)

    def with_parameters(
        self, *, population_size: int, generations: int
    ) -> "SearchConfig":
        """Set both positive integer counts for future builds and return self."""
        _validate_counts(population_size, generations, type_error=ValueError)
        self.population_size = population_size
        self.generations = generations
        return self

    def with_genome(self, genome: object | None = None) -> "SearchConfig":
        """Override the default DEAP genome or omit the argument to restore it."""
        self.genome = genome
        return self

    def with_algorithm(self, algorithm: object) -> "SearchConfig":
        """Set the evolutionary algorithm without changing the genome."""
        self.algorithm = algorithm
        return self

    def with_constraints(self, constraints: Sequence[Hook]) -> "SearchConfig":
        """Replace candidate constraints. Pass an empty sequence to clear them."""
        self.constraints = tuple(constraints)
        return self

    def with_callbacks(self, callbacks: Sequence[Hook]) -> "SearchConfig":
        """Replace search callbacks. Pass an empty sequence to clear them."""
        self.callbacks = tuple(callbacks)
        return self

    def build(self, *, random_state: int | None = None) -> GeneticSearchCV:
        """Copy the validated space and keep user-supplied components by reference."""
        self._validate_compatibility()
        return GeneticSearchCV(
            estimator=self.estimator,
            search_space=deepcopy(dict(self.search_space)),
            validation=self.validation,
            fitness=self.fitness,
            population_size=self.population_size,
            generations=self.generations,
            genome=self.genome,
            algorithm=self.algorithm,
            constraints=self.constraints,
            callbacks=self.callbacks,
            random_state=random_state,
        )

    def _validate_compatibility(self) -> None:
        validate_search_space(self.search_space, type_error=TypeError)
        _validate_estimator(self.estimator, self.search_space)
        if not callable(getattr(self.validation, "split", None)):
            raise TypeError("validation must provide a callable split method")
        _validate_fitness(self.fitness)
        _validate_hooks("constraints", self.constraints)
        _validate_hooks("callbacks", self.callbacks)
        _validate_counts(self.population_size, self.generations)
        _validate_probabilities(self.algorithm)
        if isinstance(self.genome, DeapGenome):
            self.genome._validate_compatibility(self.search_space)


def _validate_estimator(estimator: BaseEstimator, space: SearchSpace) -> None:
    try:
        parameters = estimator.get_params(deep=True)
    except (AttributeError, TypeError) as exc:
        raise TypeError("estimator must implement get_params(deep=True)") from exc
    if not isinstance(parameters, Mapping):
        raise TypeError("estimator.get_params(deep=True) must return a mapping")
    for name in space:
        if name not in parameters:
            raise ValueError(
                f"Unknown search_space parameter {name!r}. "
                "Choose a key from estimator.get_params(deep=True)."
            )


def _validate_fitness(fitness: Fitness) -> None:
    if not callable(fitness):
        raise TypeError("fitness must be a callable accepting (y_true, y_pred)")
    try:
        fitness_signature = signature(fitness)
    except (TypeError, ValueError):
        return  # Some native callables do not expose a signature.
    try:
        fitness_signature.bind(None, None)
    except TypeError as exc:
        raise TypeError("fitness must accept two arguments (y_true, y_pred)") from exc


def _validate_hooks(name: str, hooks: Sequence[Hook]) -> None:
    if not isinstance(hooks, Sequence) or isinstance(hooks, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of callables")
    for index, hook in enumerate(hooks):
        if not callable(hook):
            raise TypeError(f"{name}[{index}] must be callable")


def _validate_counts(
    population_size: int, generations: int, *, type_error: type[Exception] = TypeError
) -> None:
    counts = (("population_size", population_size), ("generations", generations))
    for name, value in counts:
        if not _is_integer(value):
            raise type_error(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be a positive integer")


def _validate_probabilities(algorithm: object) -> None:
    """Check DEAP probabilities supplied by position or by name."""
    if not isinstance(algorithm, partial):
        return
    parameters = algorithm.keywords
    if algorithm.args:
        try:
            bound = signature(algorithm.func).bind_partial(*algorithm.args)
        except (TypeError, ValueError):
            pass  # Only keyword arguments are known for opaque callables.
        else:
            parameters = bound.arguments | parameters
    for name in ("cxpb", "mutpb"):
        if name in parameters:
            _validate_probability(
                f"algorithm {name}", parameters[name], type_error=TypeError
            )
