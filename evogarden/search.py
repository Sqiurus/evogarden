"""Regression search with a shared holdout and per-fold generalization checks."""

from dataclasses import dataclass
from math import inf, isfinite
from statistics import fmean

from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d

from ._evaluation import FoldResult, evaluate_regression, take_rows
from ._evolution import evolve
from ._policies import GapPolicy
from ._validation import make_validation_plan


@dataclass(frozen=True)
class Choice:
    """A finite sequence of possible values of an estimator parameter."""

    values: tuple

    def __init__(self, values):
        if isinstance(values, (str, bytes)):
            raise TypeError("Pass choices as a sequence of values, for example ['auto'].")
        values = tuple(values)
        if not values:
            raise ValueError("Choice requires at least one value.")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class CandidateResult:
    params: dict
    folds: tuple[FoldResult, ...]
    cost: float
    rejection_reason: str | None

    @property
    def validation_mae(self):
        return fmean(fold.validation_mae for fold in self.folds)

    @property
    def worst_relative_gap(self):
        return max(fold.relative_gap for fold in self.folds)


def _check_constraints(constraints, folds):
    for number, fold in enumerate(folds, start=1):
        for constraint in constraints:
            reason = constraint(fold)
            if reason is not None:
                return f"Fold {number}: {reason}"
    return None


class GeneticSearchCV(BaseEstimator):
    """Search discrete parameter choices for a single-target regression model.

    By default, one fold exceeding 2% of its validation MAE excludes a model.
    Remaining candidates compete on mean validation MAE. Additional constraints
    receive a FoldResult and return a rejection reason or None. Optional patience
    counts generations without an improvement in the best admissible cost.
    """

    def __init__(self, estimator, search_space, *, gap_policy=None, constraints=(),
                 population_size=8, generations=5, patience=None, random_state=None):
        self.estimator = estimator
        self.search_space = search_space
        self.gap_policy = gap_policy
        self.constraints = constraints
        self.population_size = population_size
        self.generations = generations
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        """Run the search and refit the winner on all development rows, if any."""
        y = column_or_1d(y)
        check_consistent_length(X, y)
        plan = make_validation_plan(len(y), random_state=self.random_state)
        policy = self.gap_policy if self.gap_policy is not None else GapPolicy()
        choices = {name: domain.values for name, domain in self.search_space.items()}
        constraints = tuple(self.constraints)
        results = []

        def evaluate(params):
            model = clone(self.estimator).set_params(**params)
            folds = evaluate_regression(model, X, y, plan.folds)
            cost, reason = policy.assess(folds)
            if reason is None and not isfinite(cost):
                reason = "The policy returned a non-finite cost."
            if reason is None:
                reason = _check_constraints(constraints, folds)
            if reason is not None:
                cost = inf
            results.append(CandidateResult(params, folds, cost, reason))
            return cost

        executed = evolve(choices, evaluate, population_size=self.population_size,
                          generations=self.generations, patience=self.patience,
                          random_state=self.random_state)
        best = min((r for r in results if r.rejection_reason is None),
                   key=lambda r: r.cost, default=None)
        estimator = None
        if best is not None:
            estimator = clone(self.estimator).set_params(**best.params)
            estimator.fit(take_rows(X, plan.development_indices), y[plan.development_indices])

        self._X_test = take_rows(X, plan.test_indices)
        self._y_test = y[plan.test_indices]
        self.results_ = tuple(results)
        self.n_generations_ = executed
        self.best_estimator_ = estimator
        self.best_params_ = best.params.copy() if best is not None else None
        self.best_score_ = -best.cost if best is not None else None
        self.best_validation_mae_ = best.validation_mae if best is not None else None
        self.best_gap_ = best.worst_relative_gap if best is not None else None
        return self

    def _winner(self):
        check_is_fitted(self, "results_")
        if self.best_estimator_ is None:
            raise ValueError("No admissible candidate. Inspect results_ for the fold and reason.")
        return self.best_estimator_

    def predict(self, X):
        return self._winner().predict(X)

    def evaluate_test(self):
        """Compute the refitted winner's MAE on the reserved 20%."""
        model = self._winner()
        return float(mean_absolute_error(self._y_test, model.predict(self._X_test)))
