"""Acceptance tests for building a genetic search from SearchConfig."""

import random
from collections.abc import MutableMapping, MutableSequence, MutableSet
from unittest.mock import Mock, patch

import numpy as np
from nose.tools import (
    assert_equal,
    assert_is,
    assert_is_instance,
    assert_is_not,
    assert_raises_regex,
)
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


class TestBuild:
    def setUp(self):
        self.builder = eg.SearchConfig(
            estimator=Ridge(fit_intercept=False),
            search_space={"alpha": eg.Categorical([0.5, 2.0])},
            validation=KFold(n_splits=3),
            fitness=Mock(wraps=mean_squared_error),
        )

    def test_returns_a_genetic_search_with_the_configured_components(self):
        search = self.builder.build()

        assert_is_instance(search, eg.GeneticSearchCV)
        assert_is(search.estimator, self.builder.estimator)
        assert_equal(search.search_space["alpha"], eg.Categorical([0.5, 2.0]))
        assert_is(search.validation, self.builder.validation)
        assert_is(search.fitness, self.builder.fitness)

    def test_with_parameters_configures_subsequent_builds(self):
        original = self.builder.build()
        configured = self.builder.with_parameters(population_size=20, generations=10)
        search = configured.build(random_state=42)

        assert_is(configured, self.builder)
        assert_equal((original.population_size, original.generations), (8, 5))
        assert_equal((search.population_size, search.generations), (20, 10))
        assert_equal(search.random_state, 42)

    def test_with_parameters_rejects_invalid_counts_without_partial_updates(self):
        self.builder.with_parameters(population_size=20, generations=10)

        for name in ("population_size", "generations"):
            for invalid in (0, -1, 1.5, True, None):
                parameters = {"population_size": 12, "generations": 3}
                parameters[name] = invalid
                with assert_raises_regex(ValueError, name):
                    self.builder.with_parameters(**parameters)

        search = self.builder.build()
        assert_equal((search.population_size, search.generations), (20, 10))

    def test_starts_without_constraints_or_callbacks(self):
        search = self.builder.build()

        assert_equal(len(search.constraints), 0)
        assert_equal(len(search.callbacks), 0)

    def test_keeps_the_random_state_of_each_call(self):
        first = self.builder.build(random_state=42)
        second = self.builder.build(random_state=0)

        assert_equal(first.random_state, 42)
        assert_equal(second.random_state, 0)

    def test_sampling_and_mutation_share_one_reproducible_stream_per_search(self):
        self.builder.search_space = {"alpha": eg.LogReal(0.01, 10.0)}
        search = self.builder.build(random_state=42)
        other = clone(search)
        assert_is_instance(search.operators, eg.GeneticOperators)
        assert_is_not(search.operators, other.operators)

        rng = random.Random(42)
        genome = eg.DeapGenome(search.search_space, random_state=rng)
        operators = eg.GeneticOperators(search.search_space, random_state=rng)
        for _ in range(5):
            expected = genome.individual()
            operators.mutate(expected)
            for current in (search, other):
                individual = current.genome.individual()
                current.operators.mutate(individual)
                assert_equal(individual, expected)

    def test_operators_follow_the_space_and_seed_independently_of_custom_genomes(self):
        search = self.builder.build(random_state=42)
        operators = search.operators
        custom = object()
        search.set_params(genome=custom)
        assert_is(search.operators, operators)

        space = {"alpha": eg.Real(0.1, 2.0)}
        search.set_params(search_space=space)
        search.operators.mutate({"alpha": 0.7})
        search.set_params(random_state=7)
        observed = {"alpha": 0.7}
        expected = observed.copy()
        search.operators.mutate(observed)
        eg.GeneticOperators(space, random_state=7).mutate(expected)

        assert_equal(observed, expected)
        assert_is(search.genome, custom)

    def test_changes_to_the_builder_do_not_affect_an_existing_search(self):
        self.builder.search_space["alpha"] = eg.Categorical([[0.5, 2.0], [1.0, 3.0]])
        search = self.builder.build()

        self.builder.search_space["alpha"].choices[0][0] = 10.0
        self.builder.search_space["solver"] = eg.Categorical(["svd"])

        assert_equal(set(search.search_space), {"alpha"})
        assert_equal(search.search_space["alpha"].choices[0], [0.5, 2.0])

    def test_repeated_builds_return_independent_searches(self):
        first = self.builder.build()
        second = self.builder.build()

        assert_is_not(first, second)
        for left, right in (
            (first.search_space, second.search_space),
            (first.search_space["alpha"].choices, second.search_space["alpha"].choices),
            (first.constraints, second.constraints),
            (first.callbacks, second.callbacks),
        ):
            if isinstance(left, (MutableMapping, MutableSequence, MutableSet)):
                assert_is_not(left, right)

    def test_build_does_not_train_or_evaluate_candidates(self):
        with (
            patch.object(Ridge, "fit", autospec=True) as fit,
            patch.object(KFold, "split", autospec=True) as split,
        ):
            self.builder.build()

        fit.assert_not_called()
        split.assert_not_called()
        self.builder.fitness.assert_not_called()

    def test_build_does_not_advance_python_or_numpy_random_state(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            for kwargs in ({}, {"random_state": 42}):
                self.builder.build(**kwargs)

                assert_equal(random.getstate(), python_state)
                np.testing.assert_equal(np.random.get_state(), numpy_state)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
