"""Acceptance tests for mixed hyperparameter domains in the default genome."""

from math import inf, nan
from unittest.mock import patch

from nose.tools import (
    assert_almost_equal,
    assert_equal,
    assert_in,
    assert_is,
    assert_is_instance,
    assert_is_not,
    assert_raises,
    assert_raises_regex,
    assert_true,
)
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor

import evogarden as eg


class TestTypedSpace:
    def setUp(self):
        self.search = eg.SearchConfig(
            estimator=MLPRegressor(),
            search_space={
                "activation": eg.Categorical(["relu", "tanh", "logistic"]),
                "shuffle": eg.Boolean(),
                "max_iter": eg.Integer(2, 20),
                "momentum": eg.Real(0.1, 0.5),
                "learning_rate_init": eg.LogReal(1e-5, 1e-1),
                "solver": eg.Categorical(["sgd", "adam"]),
            },
            validation=KFold(n_splits=3),
            fitness=mean_squared_error,
        ).build(random_state=42)
        self.genome = self.search.genome

    def test_individual_can_be_passed_directly_to_an_estimator(self):
        individual = self.genome.individual()

        assert_is_instance(individual, dict)
        assert_equal(individual.keys(), self.search.search_space.keys())
        model = MLPRegressor(**individual)
        for name, value in individual.items():
            assert_equal(model.get_params()[name], value)

    def test_midpoints_on_linear_and_logarithmic_scales_use_original_units(self):
        with patch("random.Random.uniform", lambda self, lo, hi: (lo + hi) / 2):
            individual = self.genome.individual()

        assert_almost_equal(individual["momentum"], 0.3)
        assert_almost_equal(individual["learning_rate_init"], 0.001)

    def test_logarithmic_sampling_respects_extreme_bounds(self):
        genome = eg.DeapGenome({"scale": eg.LogReal(1e-200, 1e200)})
        with patch("random.Random.uniform", lambda self, lo, hi: lo):
            assert_equal(genome.individual()["scale"], 1e-200)
        with patch("random.Random.uniform", lambda self, lo, hi: hi):
            assert_equal(genome.individual()["scale"], 1e200)

    def test_numeric_bounds_are_inclusive(self):
        for count, real, rate in ((2, 0.1, 1e-5), (20, 0.5, 0.1)):
            params = dict(self.genome.individual())
            params.update(max_iter=count, momentum=real, learning_rate_init=rate)
            before = params.copy()
            self.search.operators.mutate(params, indpb=0)
            assert_equal(params, before)

    def test_singleton_integer_always_returns_the_only_allowed_value(self):
        genome = eg.DeapGenome({"max_iter": eg.Integer(10, 10)})

        assert_equal(genome.individual(), {"max_iter": 10})

    def test_clone_reproduces_valid_individuals_with_an_independent_generator(self):
        other = clone(self.search).genome
        assert_is_not(other, self.genome)
        for _ in range(32):
            params = self.genome.individual()
            assert_equal(params, other.individual())
            assert_in(params["activation"], ("relu", "tanh", "logistic"))
            assert_in(params["solver"], ("sgd", "adam"))
            assert_is(type(params["shuffle"]), bool)
            assert_is(type(params["max_iter"]), int)
            assert_true(2 <= params["max_iter"] <= 20)
            assert_true(0.1 <= params["momentum"] <= 0.5)
            assert_true(1e-5 <= params["learning_rate_init"] <= 0.1)

    def test_invalid_domain_definitions_are_rejected(self):
        for domain, args in (
            (eg.Categorical, ([],)),
            (eg.Categorical, ("relu",)),
            (eg.Categorical, (None,)),
            (eg.Integer, (20, 2)),
            (eg.Integer, (2.5, 20)),
            (eg.Integer, (True, 20)),
            (eg.Real, (0.5, 0.1)),
            (eg.Real, (1, 1)),
            (eg.Real, (0, inf)),
            (eg.Real, (-1e308, 1e308)),
            (eg.LogReal, (0, 1)),
            (eg.LogReal, (-1, 1)),
            (eg.LogReal, (1, 1)),
        ):
            with assert_raises(ValueError):
                domain(*args)

    def test_invalid_parameter_values_are_identified_before_mutation(self):
        params = self.genome.individual()
        for name, value in (
            ("activation", "elu"),
            ("shuffle", 1),
            ("max_iter", 1),
            ("max_iter", 2.5),
            ("momentum", nan),
            ("momentum", -1),
            ("momentum", 0.6),
            ("learning_rate_init", 0),
            ("learning_rate_init", 0.2),
        ):
            invalid = params | {name: value}
            with assert_raises_regex(ValueError, name):
                self.search.operators.mutate(invalid, indpb=1)
            assert_equal(invalid, params | {name: value})

    def test_mutation_requires_all_and_only_the_configured_parameters(self):
        params = self.genome.individual()
        missing = dict(params)
        del missing["solver"]
        for invalid in (missing, params | {"extra": False}):
            before = invalid.copy()
            with assert_raises(ValueError):
                self.search.operators.mutate(invalid, indpb=1)
            assert_equal(invalid, before)
