import random

from nose.tools import assert_raises, assert_raises_regex

from evogarden._evolution import evolve


def test_two_intercept_choices_are_each_scored_once_even_after_reproduction():
    evaluated = []

    def cost(params):
        evaluated.append(params)
        return 1.5 if params['fit_intercept'] else float('inf')

    evolve({'fit_intercept': [False, True]}, cost,
           population_size=2, generations=5, random_state=31)

    assert sorted(p['fit_intercept'] for p in evaluated) == [False, True]


def test_seed_reproduces_evaluations_without_advancing_the_global_generator():
    original_state = random.getstate()
    space = {'alpha': range(20), 'fit_intercept': [True, False]}

    def run():
        visits = []

        def cost(params):
            visits.append((params['alpha'], params['fit_intercept']))
            return abs(params['alpha'] - 4) + int(params['fit_intercept'])

        evolve(space, cost, population_size=4, generations=5, random_state=9)
        return visits

    first = run()
    assert first == run()
    assert len(first) == len(set(first))
    assert len(first) > 4
    assert set(first) <= {(a, b) for a in range(20) for b in [False, True]}
    assert random.getstate() == original_state


def test_zero_generations_evaluates_the_initial_population_only():
    visits = []

    def discard(params):
        visits.append(params)
        return float('inf')

    completed = evolve({'alpha': [1, 2, 3]}, discard,
                       population_size=2, generations=0, random_state=8)

    assert len(visits) == 2
    assert completed == 0


def test_discarded_initial_population_never_reproduces():
    visits = []

    def discard(params):
        visits.append(params)
        return float('inf')

    completed = evolve({'alpha': range(20)}, discard, population_size=2,
                       generations=12, random_state=8, patience=5)

    assert completed == 0
    assert len(visits) == 2


def test_patience_counts_generations_on_a_plateau():
    for patience, expected in [(None, 7), (2, 2), (1, 1)]:
        yield _check_plateau, patience, expected


def _check_plateau(patience, expected_generations):
    completed = evolve({'fit_intercept': [True, False]}, lambda _: 1.0,
                       population_size=2, generations=7, random_state=0,
                       patience=patience)

    assert completed == expected_generations


def test_improving_the_best_cost_restarts_patience():
    # One candidate per generation and a fixed seed give five distinct visits.
    costs = iter([3.0, 3.0, 2.0, 2.5, 2.1])
    completed = evolve({'option': range(1000)}, lambda _: next(costs),
                       population_size=1, generations=8, random_state=9,
                       patience=2)

    assert completed == 4


def _unexpected_evaluation(params):
    raise AssertionError(f"Unexpected evaluation of {params!r}")


def test_patience_requires_a_positive_integer():
    for patience in [0, -1, 1.5, True]:
        yield _check_invalid_patience, patience


def _check_invalid_patience(patience):
    with assert_raises_regex(ValueError, 'patience'):
        evolve({'x': [1]}, _unexpected_evaluation, population_size=2,
               generations=2, random_state=3, patience=patience)


def test_invalid_search_settings_are_reported_before_evaluation():
    for space, size, generations in [
        ({}, 2, 1), ({'x': []}, 2, 1), ({'x': [1]}, 0, 1), ({'x': [1]}, 2, -1),
    ]:
        yield _check_invalid_search_settings, space, size, generations


def _check_invalid_search_settings(space, size, generations):
    with assert_raises(ValueError):
        evolve(space, _unexpected_evaluation, population_size=size,
               generations=generations, random_state=1)
