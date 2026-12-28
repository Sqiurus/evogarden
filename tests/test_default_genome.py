"""Acceptance tests for the DEAP genome derived from the search space."""

import random

import numpy as np
from deap import base, tools
from nose.tools import (
    assert_equal,
    assert_false,
    assert_greater,
    assert_in,
    assert_is,
    assert_is_instance,
    assert_is_not,
    assert_raises,
    assert_raises_regex,
)
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


class TestDefaultGenome:
    def setUp(self):
        self.builder = eg.SearchConfig(
            estimator=Ridge(),
            search_space={
                "fit_intercept": [True, False],
                "alpha": [0.1, 1.0, 10.0],
                "solver": ["svd"],
            },
            validation=KFold(n_splits=3),
            fitness=mean_squared_error,
        )

    def test_default_genome_decodes_indices_in_search_space_order(self):
        genome = self.builder.build().genome

        assert_is_instance(genome, eg.DeapGenome)
        assert_is(self.builder.genome, None)
        assert_equal(
            genome.decode([1, 2, 0]),
            {"fit_intercept": False, "alpha": 10.0, "solver": "svd"},
        )

    def test_encoding_follows_the_space_even_if_params_are_in_another_order(self):
        genome = self.builder.build().genome
        params = {"alpha": 1.0, "solver": "svd", "fit_intercept": True}
        individual = genome.encode(params)

        assert_equal(individual, [0, 1, 0])
        assert_false(individual.fitness.valid)
        assert_equal(genome.decode(individual), params)

    def test_encode_rejects_missing_parameters_and_unknown_candidates(self):
        genome = self.builder.build().genome
        with assert_raises_regex(ValueError, "parameter names"):
            genome.encode({"alpha": 1.0})
        with assert_raises_regex(ValueError, "alpha"):
            genome.encode({"fit_intercept": True, "alpha": 9.0, "solver": "svd"})

    def test_deap_individuals_have_valid_genes_and_independent_fitness(self):
        search = self.builder.build(random_state=42)
        first, second = tools.initRepeat(list, search.genome.individual, 2)

        assert_is_not(first, second)
        assert_is_not(first.fitness, second.fitness)
        for individual in (first, second):
            assert_is_instance(individual, list)
            assert_is_instance(individual.fitness, base.Fitness)
            assert_false(individual.fitness.valid)
            assert_equal(len(individual), len(search.search_space))
            for gene, choices in zip(individual, search.search_space.values()):
                assert_is(type(gene), int)
                assert_in(gene, range(len(choices)))

    def test_separate_builds_reproduce_samples_without_changing_global_rng(self):
        first = self.builder.build(random_state=42).genome
        second = self.builder.build(random_state=42).genome
        assert_is_not(first, second)

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            samples = tools.initRepeat(list, first.individual, 10)
            assert_greater(len({tuple(sample) for sample in samples}), 1)
            assert_equal(samples, tools.initRepeat(list, second.individual, 10))
            assert_equal(random.getstate(), python_state)
            np.testing.assert_equal(np.random.get_state(), numpy_state)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def test_each_build_uses_its_own_snapshot_of_the_candidates(self):
        first = self.builder.build()
        self.builder.search_space["alpha"][0] = 5.0
        second = self.builder.build()

        assert_equal(first.genome.decode([0, 0, 0])["alpha"], 0.1)
        assert_equal(second.genome.decode([0, 0, 0])["alpha"], 5.0)

    def test_a_custom_genome_can_be_replaced_with_the_automatic_one(self):
        custom = {}
        first = self.builder.with_genome(custom).build()
        second = self.builder.with_genome().build()

        assert_is(first.genome, custom)
        assert_is_instance(second.genome, eg.DeapGenome)
        self.builder.with_genome(custom).with_genome(None)
        assert_is_instance(self.builder.build().genome, eg.DeapGenome)

    def test_cloned_search_rebuilds_its_genome_for_a_new_space_and_seed(self):
        original = self.builder.build(random_state=42)
        search = clone(original)
        search.set_params(search_space={"alpha": [0.1, 1.0, 10.0]})
        assert_equal(search.genome.decode([1]), {"alpha": 1.0})
        assert_equal(len(original.genome.individual()), 3)

        search.set_params(random_state=7)
        expected = eg.DeapGenome(search.search_space, random_state=7)
        assert_equal(
            tools.initRepeat(list, search.genome.individual, 10),
            tools.initRepeat(list, expected.individual, 10),
        )

    def test_set_params_keeps_custom_genome_until_explicitly_reset(self):
        custom = object()
        search = self.builder.build().set_params(genome=custom)
        search.set_params(random_state=7)
        assert_is(search.genome, custom)
        assert_is(search.get_params()["genome"], custom)

        search.set_params(genome=None)
        assert_is_instance(search.genome, eg.DeapGenome)

    def test_genome_requires_at_least_one_parameter(self):
        with assert_raises_regex(ValueError, "search_space"):
            eg.DeapGenome({})

    def test_build_identifies_a_parameter_without_candidates(self):
        self.builder.search_space["alpha"] = []

        with assert_raises_regex(ValueError, "alpha"):
            self.builder.build()

    def test_decode_rejects_wrong_length_and_invalid_indices(self):
        genome = self.builder.build().genome

        for indices in (
            [0, 0],
            [0, 0, 0, 0],
            [-1, 0, 0],
            [0, 3, 0],
            [0, 1.5, 0],
            [True, 0, 0],
        ):
            with assert_raises(ValueError):
                genome.decode(indices)
