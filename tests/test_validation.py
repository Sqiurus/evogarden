import numpy as np

from evogarden._validation import make_validation_plan


def test_each_development_car_is_validated_once_and_test_cars_stay_out():
    for n_cars in (93, 120):
        yield check_development_and_holdout, n_cars


def check_development_and_holdout(n_cars):
    plan = make_validation_plan(n_cars, random_state=13)
    test = set(plan.test_indices)
    development = set(plan.development_indices)

    assert len(test) == int(np.ceil(0.2 * n_cars))
    assert test.isdisjoint(development)
    assert test | development == set(range(n_cars))
    assert len(plan.folds) == 4

    seen = []
    for train, validation in plan.folds:
        assert set(train).isdisjoint(validation)
        assert set(train) | set(validation) == development
        assert abs(len(validation) - len(development) / 4) < 1
        seen.extend(validation)
    assert sorted(seen) == sorted(development)
