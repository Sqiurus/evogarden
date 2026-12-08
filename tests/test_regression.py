import numpy as np
from numpy.testing import assert_allclose
from sklearn.linear_model import LinearRegression

from evogarden._evaluation import evaluate_regression
from evogarden._validation import make_validation_plan


def test_linear_regression_reports_the_error_and_gap_on_each_fold():
    """A known change in validation mileage must appear in that fold's gap."""
    plan = make_validation_plan(120, random_state=7)
    folds = plan.folds
    weight = np.ones((120, 1))
    mpg = np.full(120, 25.0)
    mpg[folds[0][1]] += 6.0
    estimator = LinearRegression()

    scores = evaluate_regression(estimator, weight, mpg, folds)

    assert len(scores) == 4
    assert_allclose(scores[0].train_mae, 0, atol=1e-12)
    assert_allclose(scores[0].validation_mae, 6, rtol=1e-6)
    assert_allclose(scores[0].gap, 6, rtol=1e-6)
    assert scores[1].gap < 0
    assert not hasattr(estimator, "coef_")

    mpg[plan.test_indices] = 10_000
    assert evaluate_regression(estimator, weight, mpg, folds) == scores
