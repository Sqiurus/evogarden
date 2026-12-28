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
    assert_raises_regex,
    assert_true,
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
                "fit_intercept": eg.Boolean(),
                "alpha": eg.Categorical([0.1, 1.0, 10.0]),
                "solver": eg.Categorical(["svd"]),
            },
            validation=KFold(n_splits=3),
            fitness=mean_squared_error,
        )

    def test_default_genome_produces_estimator_parameters(self):
        genome = self.builder.build().genome
        individual = genome.individual()

        assert_is_instance(genome, eg.DeapGenome)
        assert_is(self.builder.genome, None)
        model = Ridge().set_params(**individual)
        assert_equal(model.solver, "svd")
        assert_in(model.alpha, (0.1, 1.0, 10.0))
        assert_is(type(model.fit_intercept), bool)

    def test_deap_individuals_have_valid_values_and_independent_fitness(self):
        search = self.builder.build(random_state=42)
        first, second = tools.initRepeat(list, search.genome.individual, 2)

        assert_is_not(first, second)
        assert_is_not(first.fitness, second.fitness)
        for individual in (first, second):
            assert_is_instance(individual, dict)
            assert_is_instance(individual.fitness, base.Fitness)
            assert_false(individual.fitness.valid)
            assert_equal(individual.keys(), search.search_space.keys())
            for name, domain in search.search_space.items():
                assert_true(domain.contains(individual[name]))

    def test_separate_builds_reproduce_samples_without_changing_global_rng(self):
        first = self.builder.build(random_state=42).genome
        second = self.builder.build(random_state=42).genome
        assert_is_not(first, second)

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            samples = tools.initRepeat(list, first.individual, 10)
            assert_greater(len({tuple(sample.items()) for sample in samples}), 1)
            assert_equal(samples, tools.initRepeat(list, second.individual, 10))
            assert_equal(random.getstate(), python_state)
            np.testing.assert_equal(np.random.get_state(), numpy_state)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def test_each_build_uses_its_own_snapshot_of_the_candidates(self):
        self.builder.search_space["alpha"] = eg.Categorical([0.1])
        first = self.builder.build()
        self.builder.search_space["alpha"].choices[0] = 5.0
        second = self.builder.build()

        assert_equal(first.genome.individual()["alpha"], 0.1)
        assert_equal(second.genome.individual()["alpha"], 5.0)

    def test_mutable_choices_are_independent_across_individuals(self):
        domain = eg.Categorical([[0.1, 1.0]])
        genome = eg.DeapGenome({"alpha": domain})
        first, second = genome.individual(), genome.individual()

        first["alpha"].append(2.0)

        assert_equal(second["alpha"], [0.1, 1.0])
        assert_equal(domain.choices, [[0.1, 1.0]])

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
        search.set_params(search_space={"alpha": eg.LogReal(0.1, 10.0)})
        assert_equal(set(search.genome.individual()), {"alpha"})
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

    def test_untyped_spaces_are_rejected_before_an_existing_search_changes(self):
        search = self.builder.build()
        original = search.search_space
        invalid = {"alpha": [0.1, 1.0]}
        with assert_raises_regex(ValueError, "alpha"):
            eg.DeapGenome(invalid)
        with assert_raises_regex(ValueError, "alpha"):
            search.set_params(search_space=invalid)
        assert_is(search.search_space, original)
        self.builder.search_space["alpha"] = [0.1, 1.0]
        with assert_raises_regex(ValueError, "alpha"):
            self.builder.build()

    def test_parameter_names_must_be_usable_as_keywords(self):
        with assert_raises_regex(ValueError, "parameter names"):
            eg.DeapGenome({1: eg.Boolean()})
