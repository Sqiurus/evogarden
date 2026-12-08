from sklearn.linear_model import LinearRegression

import evogarden as eg
from examples.auto_mpg import load_auto_mpg


def test_auto_mpg_keeps_all_cars_and_respects_the_chosen_survival_rule():
    """Con los mismos autos, cambiar de descarte a penalización puede dar un ganador."""
    X, y = load_auto_mpg()
    assert X.shape == (398, 3)
    search = eg.GeneticSearchCV(
        LinearRegression(), {"fit_intercept": eg.Choice([True, False])}, random_state=42
    ).fit(X, y)

    assert search.best_params_ is None
    assert len(search.results_) == 2
    assert all(candidate.worst_relative_gap > 0.02 for candidate in search.results_)

    search.set_params(gap_policy=eg.GapPolicy(action="penalize")).fit(X, y)
    assert search.best_params_ == {"fit_intercept": True}
    assert all(candidate.rejection_reason is None for candidate in search.results_)
