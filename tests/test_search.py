import numpy as np
from numpy.testing import assert_allclose, assert_raises_regex
from sklearn.linear_model import LinearRegression

import evogarden as eg
from evogarden._validation import make_validation_plan


def test_common_interface_fits_the_best_admissible_model_and_tests_it_separately():
    X = np.zeros((120, 1))
    y = np.full(120, 25.0)
    plan = make_validation_plan(len(y), random_state=7)
    y[plan.test_indices] += 10
    search = eg.GeneticSearchCV(LinearRegression(),
                                {"fit_intercept": eg.Choice([False, True])},
                                random_state=7).fit(X, y)

    assert len(search.results_) == 2
    assert search.best_params_ == {"fit_intercept": True}
    assert search.best_validation_mae_ == 0
    assert search.best_gap_ == 0
    assert_allclose(search.predict([[0]]), [25], rtol=1e-6)
    assert_allclose(search.evaluate_test(), 10, rtol=1e-6)


def test_one_fold_can_exclude_a_candidate_even_when_the_other_three_pass():
    X = np.ones((120, 1))
    y = np.full(120, 25.0)
    plan = make_validation_plan(len(y), random_state=7)
    y[plan.folds[0][1]] += 6
    search = eg.GeneticSearchCV(LinearRegression(), {"fit_intercept": eg.Choice([True])},
                                random_state=7).fit(X, y)

    assert search.best_params_ is None
    assert search.results_[0].rejection_reason
    assert_allclose(search.results_[0].worst_relative_gap, 1.0, rtol=1e-6)
    with assert_raises_regex(ValueError, "admissible"):
        search.evaluate_test()


def test_statistical_interface_changes_the_policy_and_can_apply_a_fold_constraint():
    X = np.ones((120, 1))
    y = np.full(120, 25.0)
    plan = make_validation_plan(len(y), random_state=7)
    y[plan.folds[0][1]] += 6
    search = eg.GeneticSearchCV(
        LinearRegression(), {"fit_intercept": eg.Choice([True])},
        random_state=7, gap_policy=eg.GapPolicy(tolerance=0.02, action="penalize")
    ).fit(X, y)
    result, = search.results_
    assert search.best_params_ == {"fit_intercept": True}
    assert len(result.folds) == 4
    assert result.cost > result.validation_mae

    def max_error(fold):
        return "MAE exceeds 5 mpg" if fold.validation_mae > 5 else None

    search.set_params(constraints=[max_error]).fit(X, y)
    assert search.best_estimator_ is None
    assert "MAE exceeds 5 mpg" in search.results_[0].rejection_reason


def test_a_custom_infinite_cost_cannot_be_refitted_as_a_winner():
    class Inadmissible:
        def assess(self, folds):
            return float("inf"), None

    search = eg.GeneticSearchCV(
        LinearRegression(), {"fit_intercept": eg.Choice([True])},
        random_state=7, gap_policy=Inadmissible()
    ).fit(np.ones((20, 1)), np.arange(20))
    assert search.best_estimator_ is None
    assert search.results_[0].rejection_reason
