"""Acceptance tests for configuring a genome and an evolutionary algorithm."""

from types import SimpleNamespace
from unittest.mock import sentinel

from nose.tools import assert_equal, assert_is, assert_raises
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


def _make_builder():
    return eg.SearchConfig(
        estimator=Ridge(),
        search_space={"alpha": eg.LogReal(0.1, 1.0)},
        validation=KFold(n_splits=3),
        fitness=mean_squared_error,
    )


class TestGenomeAndAlgorithm:
    def setUp(self):
        self.builder = _make_builder()

    def test_with_genome_updates_and_returns_the_builder(self):
        result = self.builder.with_genome(sentinel.genome)

        assert_is(result, self.builder)
        assert_is(self.builder.genome, sentinel.genome)
        assert_is(self.builder.build().genome, sentinel.genome)

    def test_with_algorithm_updates_and_returns_the_builder(self):
        result = self.builder.with_algorithm(sentinel.algorithm)

        assert_is(result, self.builder)
        assert_is(self.builder.algorithm, sentinel.algorithm)
        assert_is(self.builder.build().algorithm, sentinel.algorithm)

    def test_replacing_the_genome_preserves_the_algorithm(self):
        self.builder.with_genome(sentinel.genome).with_algorithm(sentinel.algorithm)
        self.builder.with_genome(sentinel.new_genome)

        assert_is(self.builder.genome, sentinel.new_genome)
        assert_is(self.builder.algorithm, sentinel.algorithm)

    def test_replacing_the_algorithm_preserves_the_genome(self):
        self.builder.with_algorithm(sentinel.algorithm).with_genome(sentinel.genome)
        self.builder.with_algorithm(sentinel.new_algorithm)

        assert_is(self.builder.algorithm, sentinel.new_algorithm)
        assert_is(self.builder.genome, sentinel.genome)

    def test_with_algorithm_does_not_accept_a_second_genome(self):
        with assert_raises(TypeError):
            self.builder.with_algorithm(sentinel.algorithm, genome=sentinel.genome)

    def test_the_genome_is_not_written_into_the_algorithm(self):
        algorithm = SimpleNamespace(name="eaSimple")
        self.builder.with_algorithm(algorithm).with_genome(sentinel.genome)
        search = self.builder.build()

        assert_is(search.genome, sentinel.genome)
        for component in (algorithm, self.builder.algorithm, search.algorithm):
            assert_equal(component, SimpleNamespace(name="eaSimple"))

    def test_both_orders_build_the_same_genome_and_algorithm(self):
        genome_first = (
            self.builder.with_genome(sentinel.genome)
            .with_algorithm(SimpleNamespace(name="eaSimple"))
            .build()
        )
        algorithm_first = (
            _make_builder()
            .with_algorithm(SimpleNamespace(name="eaSimple"))
            .with_genome(sentinel.genome)
            .build()
        )

        for search in (genome_first, algorithm_first):
            assert_is(search.genome, sentinel.genome)
            assert_equal(search.algorithm, SimpleNamespace(name="eaSimple"))

    def test_build_preserves_the_evolution_parameters_and_seed(self):
        search = (
            self.builder.with_parameters(population_size=20, generations=10)
            .with_genome(sentinel.genome)
            .with_algorithm(sentinel.algorithm)
            .build(random_state=42)
        )

        assert_equal(search.population_size, 20)
        assert_equal(search.generations, 10)
        assert_equal(search.random_state, 42)

    def test_reconfiguring_the_builder_leaves_previous_searches_unchanged(self):
        first = (
            self.builder.with_genome(sentinel.genome)
            .with_algorithm(sentinel.algorithm)
            .build()
        )
        second = (
            self.builder.with_genome(sentinel.new_genome)
            .with_algorithm(sentinel.new_algorithm)
            .build()
        )

        assert_is(first.genome, sentinel.genome)
        assert_is(first.algorithm, sentinel.algorithm)
        assert_is(second.genome, sentinel.new_genome)
        assert_is(second.algorithm, sentinel.new_algorithm)
