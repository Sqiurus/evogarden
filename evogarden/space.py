"""Typed hyperparameter domains for sampling and validating native values."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import exp, isfinite, log
from numbers import Integral, Real as RealNumber
from random import Random

from numpy import ndarray


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, RealNumber) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return _is_real(value) and isfinite(value)


def _validate_probability(
    name: str, value: float, *, type_error: type[Exception] = ValueError
) -> None:
    if not _is_real(value):
        raise type_error(f"{name} must be a real number between 0 and 1")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1 inclusive")


@dataclass(frozen=True)
class Categorical:
    """Unordered choices with no notion of distance between them."""

    choices: Sequence[object]

    def __post_init__(self) -> None:
        choices = self.choices
        is_array = isinstance(choices, ndarray) and choices.ndim > 0
        is_sequence = isinstance(choices, Sequence) and not isinstance(
            choices, (str, bytes)
        )
        if not (is_sequence or is_array):
            raise ValueError("expected a sequence of candidates")
        if len(choices) == 0:
            raise ValueError("expected at least one candidate")

    def sample(self, rng: Random) -> object:
        return deepcopy(rng.choice(self.choices))

    def contains(self, value: object) -> bool:
        return value in self.choices


@dataclass(frozen=True)
class Boolean:
    """A boolean flag."""

    def sample(self, rng: Random) -> bool:
        return rng.choice((False, True))

    def contains(self, value: object) -> bool:
        return isinstance(value, bool)


@dataclass(frozen=True)
class Integer:
    """An integer interval including both endpoints."""

    low: int
    high: int

    def __post_init__(self) -> None:
        integer_bounds = _is_integer(self.low) and _is_integer(self.high)
        if not integer_bounds or self.low > self.high:
            raise ValueError("Integer requires integer bounds with low <= high")
        # Use Python integers for interval arithmetic, including NumPy bounds.
        object.__setattr__(self, "low", int(self.low))
        object.__setattr__(self, "high", int(self.high))

    def sample(self, rng: Random) -> int:
        return rng.randint(self.low, self.high)

    def contains(self, value: object) -> bool:
        return _is_integer(value) and self.low <= value <= self.high


@dataclass(frozen=True)
class Real:
    """Continuous interval sampled on a linear scale."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not _is_finite_real(self.low) or not _is_finite_real(self.high):
            raise ValueError("expected finite real bounds")
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "high", float(self.high))
        if self.low >= self.high or not isfinite(self.high - self.low):
            raise ValueError("expected low < high with finite interval width")

    def sample(self, rng: Random) -> float:
        return rng.uniform(self.low, self.high)

    def contains(self, value: object) -> bool:
        return _is_finite_real(value) and self.low <= value <= self.high


class LogReal(Real):
    """Positive values sampled on a logarithmic scale."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.low <= 0 or log(self.low) == log(self.high):
            raise ValueError("LogReal requires distinct positive logarithmic bounds")

    def sample(self, rng: Random) -> float:
        return self._exp(rng.uniform(log(self.low), log(self.high)))

    def _exp(self, value: float) -> float:
        # Rounding after exponentiation can otherwise cross a bound.
        return min(self.high, max(self.low, exp(value)))


Dimension = Categorical | Boolean | Integer | Real
SearchSpace = Mapping[str, Dimension]


def _domain_is_subset(source: Dimension, target: Dimension) -> bool:
    """Can the operators accept every value drawn from the source domain?"""
    if source is target:
        return True
    if isinstance(source, Categorical):
        values = source.choices
    elif isinstance(source, Boolean):
        values = (False, True)
    elif isinstance(target, Categorical):
        # Only enumerate integers if the list could hold the entire interval.
        if not isinstance(source, Integer):
            return False
        if source.high - source.low + 1 > len(target.choices):
            return False
        values = range(source.low, source.high + 1)
    else:
        # For two intervals it suffices to check the endpoints.
        values = (source.low, source.high)
    return len(values) > 0 and all(target.contains(value) for value in values)


def validate_search_space(
    search_space: SearchSpace, *, type_error: type[Exception] = ValueError
) -> None:
    """Require a nonempty mapping of parameter names to typed domains."""
    if search_space is None:
        raise type_error("search_space must not be None. Provide a mapping of domains.")
    if not isinstance(search_space, Mapping):
        raise type_error("search_space must be a mapping of parameter names to domains")
    if not search_space:
        raise ValueError("search_space must contain at least one parameter")
    for name, domain in search_space.items():
        if not isinstance(name, str):
            raise type_error("search_space parameter names must be strings")
        if not isinstance(domain, Dimension):
            raise type_error(
                f"{name} requires a typed domain: Categorical, Boolean, "
                "Integer, Real or LogReal"
            )
        # A frozen Categorical can still hold a mutable list of choices.
        if isinstance(domain, Categorical) and len(domain.choices) == 0:
            raise ValueError(f"{name} requires at least one categorical choice")


class _SpaceComponent:
    """Bind a genome or its operators to typed domains and a random stream."""

    def __init__(
        self, search_space: SearchSpace, *, random_state: int | Random | None = None
    ) -> None:
        validate_search_space(search_space)
        self._domains = dict(search_space)
        self._rng = (
            random_state if isinstance(random_state, Random) else Random(random_state)
        )
