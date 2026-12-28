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

    def test_both_configuration_orders_leave_the_algorithm_unchanged(self):
        for genome_first in (True, False):
            builder = _make_builder()
            algorithm = SimpleNamespace(name="eaSimple")
            if genome_first:
                builder.with_genome(sentinel.genome).with_algorithm(algorithm)
            else:
                builder.with_algorithm(algorithm).with_genome(sentinel.genome)

            search = builder.build()

            assert_is(search.genome, sentinel.genome)
            assert_is(builder.algorithm, algorithm)
            assert_is(search.algorithm, algorithm)
            assert_equal(algorithm, SimpleNamespace(name="eaSimple"))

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
