"""Acceptance tests for uniform crossover of named hyperparameters."""

import random
from copy import deepcopy
from math import nan
from unittest.mock import patch

from deap import base
from nose.tools import (
    assert_equal,
    assert_false,
    assert_is,
    assert_is_not,
    assert_raises_regex,
)

import evogarden as eg


class TestReproduction:
    def setUp(self):
        self.space = {
            "layers": eg.Categorical([[8], [16, 8]]),
            "shuffle": eg.Boolean(),
            "depth": eg.Integer(1, 4),
            "momentum": eg.Real(0, 1),
            "rate": eg.LogReal(1e-5, 0.1),
        }
        self.rng = random.Random(17)
        self.operators = eg.GeneticOperators(self.space, random_state=self.rng)
        genome = eg.DeapGenome(self.space, random_state=42)
        self.left = genome.individual()
        self.right = genome.individual()
        self.left.update(layers=[8], shuffle=True, depth=1, momentum=0.3, rate=1e-4)
        self.right.update(
            layers=[16, 8], shuffle=False, depth=4, momentum=0.8, rate=0.1
        )
        self.left.fitness.values = (0.7,)
        self.right.fitness.values = (0.9,)

    def test_uniform_crossover_by_name_leaves_evaluated_parents_intact(self):
        toolbox = base.Toolbox()
        toolbox.register("mate", self.operators.reproduce)
        # Parameter order in the parent must not change which genes are paired.
        self.right["layers"] = self.right.pop("layers")
        before = deepcopy((self.left, self.right))
        with patch.object(self.rng, "random", side_effect=[0.4, 0.6, 0.2, 0.8, 0.1]):
            first, second = toolbox.mate(self.left, self.right)

        assert_equal(first, dict(self.left, layers=[16, 8], depth=4, rate=0.1))
        assert_equal(second, dict(self.right, layers=[8], depth=1, rate=1e-4))
        assert_false(first.fitness.valid)
        assert_false(second.fitness.valid)
        first["layers"].append(32)
        assert_equal((self.left, self.right), before)
        assert_equal(self.left.fitness.values, (0.7,))
        assert_equal(self.right.fitness.values, (0.9,))

    def test_no_crossover_preserves_scores_on_independent_copies(self):
        children = self.operators.reproduce(self.left, self.right, indpb=0)

        for child, parent in zip(children, (self.left, self.right)):
            assert_equal(child, parent)
            assert_is_not(child, parent)
            assert_is_not(child["layers"], parent["layers"])
            assert_is_not(child.fitness, parent.fitness)
            assert_equal(child.fitness.values, parent.fitness.values)

    def test_repeated_parent_produces_independent_children_with_valid_scores(self):
        first, second = self.operators.reproduce(self.left, self.left, indpb=1)

        assert_equal(first.fitness.values, (0.7,))
        first["layers"].append(32)
        del first.fitness.values
        assert_equal(second["layers"], [8])
        assert_equal(self.left["layers"], [8])
        assert_equal(second.fitness.values, (0.7,))
        assert_equal(self.left.fitness.values, (0.7,))

    def test_full_crossover_also_supports_plain_parameter_dictionaries(self):
        left, right = dict(self.left), dict(self.right)
        first, second = self.operators.reproduce(left, right, indpb=1)

        assert_equal(first, self.right)
        assert_equal(second, self.left)
        assert_is_not(first["layers"], right["layers"])
        assert_is_not(second["layers"], left["layers"])

    def test_crossing_a_count_and_an_equal_fraction_invalidates_fitness(self):
        space = {"max_features": eg.Categorical([1, 1.0])}
        genome = eg.DeapGenome(space)
        left, right = genome.individual(), genome.individual()
        left["max_features"], right["max_features"] = 1, 1.0
        left.fitness.values = right.fitness.values = (0.7,)

        first, second = eg.GeneticOperators(space).reproduce(left, right, indpb=1)

        assert_is(type(first["max_features"]), float)
        assert_is(type(second["max_features"]), int)
        assert_false(first.fitness.valid)
        assert_false(second.fitness.valid)

    def test_bad_inputs_are_rejected_before_drawing_random_numbers(self):
        state = self.rng.getstate()
        for invalid in (-0.1, 1.1, True, nan, None):
            with assert_raises_regex(ValueError, "indpb"):
                self.operators.reproduce(self.left, self.right, indpb=invalid)
        with assert_raises_regex(ValueError, "parameter names"):
            self.operators.reproduce({}, self.right)
        with assert_raises_regex(ValueError, "depth"):
            self.operators.reproduce(self.left, dict(self.right, depth=0))
        assert_equal(self.rng.getstate(), state)

    def test_seeded_crossover_uses_only_the_local_random_stream(self):
        other = eg.GeneticOperators(self.space, random_state=17)
        state = random.getstate()
        try:
            for _ in range(10):
                assert_equal(
                    self.operators.reproduce(self.left, self.right),
                    other.reproduce(self.left, self.right),
                )
            assert_equal(random.getstate(), state)
        finally:
            random.setstate(state)
