from math import inf, isclose
from types import SimpleNamespace

from nose.tools import assert_raises

from evogarden._policies import GapPolicy, ResidualNormality


def fold(train, calibration):
    return SimpleNamespace(train_mae=train, validation_mae=calibration, gap=calibration - train)


def test_one_bad_fold_excludes_a_candidate_even_if_its_average_gap_is_small():
    scores = (fold(5.5, 5), fold(4.89, 5), fold(5.5, 5), fold(5.5, 5))
    cost, reason = GapPolicy().assess(scores)
    assert cost == inf
    assert "2" in reason


def test_two_percent_of_the_calibration_error_is_allowed_at_every_scale():
    for scale in [0.1, 1, 1e-12, 1e12]:
        yield _check_boundary, scale


def _check_boundary(scale):
    at_limit = fold(4.9 * scale, 5 * scale)
    assert GapPolicy().assess((at_limit,)) == (5 * scale, None)
    above_limit = fold(4.899 * scale, 5 * scale)
    assert GapPolicy().assess((above_limit,))[0] == inf


def test_zero_calibration_error_and_negative_gaps_are_admissible():
    assert GapPolicy().assess((fold(0, 0), fold(2, 0))) == (0, None)


def test_weighted_penalty_uses_the_excess_in_each_fold():
    scores = (fold(4.5, 5), fold(4, 3))
    cost, reason = GapPolicy(tolerance=0.02, action="penalize", weight=2).assess(scores)
    assert reason is None
    assert isclose(cost, 4 + 2 * (0.4 / 2))


def test_invalid_policy_settings_raise():
    for kwargs in [
        {"tolerance": -1}, {"weight": -1}, {"weight": float("nan")},
        {"tolerance": inf}, {"action": "unknown"},
    ]:
        yield _check_invalid_policy, kwargs


def _check_invalid_policy(kwargs):
    with assert_raises(ValueError):
        GapPolicy(**kwargs)


def test_normality_constraint_can_exclude_a_fold_with_skewed_residuals():
    rule = ResidualNormality()
    assert rule(SimpleNamespace(validation_residuals=[0] * 15 + [10])) is not None
    assert rule(SimpleNamespace(validation_residuals=[-1.5, -.9, -.4, -.1, .1, .4, .9, 1.5])) is None


def test_normality_constraint_reports_untestable_residuals():
    for residuals in [[], [0, 1], [1, 1, 1], [1, 2, float("nan")]]:
        yield _check_untestable_residuals, residuals


def _check_untestable_residuals(residuals):
    assert ResidualNormality()(SimpleNamespace(validation_residuals=residuals)) is not None


def test_normality_requires_a_valid_significance_level():
    for alpha in [0, 1, float("nan")]:
        yield _check_invalid_significance, alpha


def _check_invalid_significance(alpha):
    with assert_raises(ValueError):
        ResidualNormality(alpha)
