"""Acceptance tests for domain-aware DEAP mutation."""

import random
from math import nan
from unittest.mock import patch

from deap import base
from nose.tools import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_is,
    assert_raises_regex,
    assert_true,
)

import evogarden as eg


class TestMutation:
    def test_mutation_belongs_to_operators_only(self):
        space = {
            "activation": eg.Categorical(["relu", "tanh"]),
            "shuffle": eg.Boolean(),
            "depth": eg.Integer(2, 20),
            "momentum": eg.Real(0.1, 0.5),
            "rate": eg.LogReal(1e-5, 1),
        }

        assert_false(hasattr(eg.DeapGenome(space), "mutate"))
        for domain in space.values():
            assert_false(hasattr(domain, "mutate"))

    def test_deap_mutation_flips_booleans_in_place_and_invalidates_fitness(self):
        space = {"shuffle": eg.Boolean()}
        individual = eg.DeapGenome(space).individual()
        individual["shuffle"] = True
        individual.fitness.values = (0.8,)
        operators = eg.GeneticOperators(space)
        toolbox = base.Toolbox()
        toolbox.register("mutate", operators.mutate)

        (mutant,) = toolbox.mutate(individual)

        assert_is(mutant, individual)
        assert_is(mutant["shuffle"], False)
        assert_false(mutant.fitness.valid)

    def test_choosing_a_category_considers_all_alternatives_in_any_order(self):
        labels = ["relu", "tanh", "gelu", "sigmoid"]
        for ordering in (labels, labels[::-1], sorted(labels)):
            operators = eg.GeneticOperators({"activation": eg.Categorical(ordering)})
            individual = {"activation": "relu"}
            with patch.object(random.Random, "choice", return_value="tanh") as choice:
                operators.mutate(individual, indpb=1)

            alternatives = choice.call_args.args[0]
            assert_equal(sorted(alternatives), sorted(labels[1:]))
            assert_equal(individual["activation"], "tanh")

    def test_numeric_categories_are_nominal_and_singletons_stay_fixed(self):
        operators = eg.GeneticOperators(
            {
                "alpha": eg.Categorical([0.001, 0.002, 0.1]),
                "solver": eg.Categorical(["svd"]),
            },
            random_state=4,
        )
        outcomes = set()
        for _ in range(32):
            individual = {"solver": "svd", "alpha": 0.001}
            operators.mutate(individual, indpb=1)
            outcomes.add((individual["alpha"], individual["solver"]))
        assert_equal(outcomes, {(0.002, "svd"), (0.1, "svd")})

    def test_integer_steps_are_local_and_outward_steps_are_rejected(self):
        operators = eg.GeneticOperators({"depth": eg.Integer(2, 20)}, random_state=42)
        for start, expected in ((2, {2, 3}), (10, {9, 11}), (20, {19, 20})):
            outcomes = set()
            for _ in range(32):
                individual = {"depth": start}
                operators.mutate(individual)
                outcomes.add(individual["depth"])
            assert_equal(outcomes, expected)

    def test_gaussian_steps_reflect_and_use_the_correct_scale(self):
        space = {"x": eg.Real(-5, 5), "rate": eg.LogReal(1e-5, 1)}
        operators = eg.GeneticOperators(space)
        individual = {"x": 4.5, "rate": 0.001}

        # Two standard deviations move 20% of each interval in gene space.
        with patch.object(
            random.Random, "gauss", lambda self, mu, sigma: mu + 2 * sigma
        ):
            operators.mutate(individual, indpb=1)

        assert_almost_equal(individual["x"], 3.5)
        assert_almost_equal(individual["rate"], 0.01)

    def test_unchanged_genes_keep_their_fitness(self):
        for domain, probability in ((eg.Boolean(), 0), (eg.Integer(5, 5), 1)):
            space = {"value": domain}
            individual = eg.DeapGenome(space).individual()
            before = dict(individual)
            individual.fitness.values = (0.6,)

            eg.GeneticOperators(space).mutate(individual, indpb=probability)

            assert_equal(individual, before)
            assert_equal(individual.fitness.values, (0.6,))

    def test_bad_inputs_do_not_partially_mutate_an_individual(self):
        operators = eg.GeneticOperators({"flag": eg.Boolean(), "x": eg.Real(0, 1)})
        individual = {"flag": True, "x": 0.5}
        for indpb in (-0.1, 1.1, nan, True, "0.5"):
            with assert_raises_regex(ValueError, "indpb"):
                operators.mutate(individual, indpb=indpb)

        individual["x"] = -1
        with assert_raises_regex(ValueError, "x"):
            operators.mutate(individual, indpb=1)
        assert_equal(individual, {"flag": True, "x": -1})

    def test_seeded_mutations_are_reproducible_and_use_a_local_generator(self):
        space = {"x": eg.Real(-1, 1), "rate": eg.LogReal(1e-5, 0.1)}
        left = eg.GeneticOperators(space, random_state=17)
        right = eg.GeneticOperators(space, random_state=17)
        first = {"x": 0.0, "rate": 0.001}
        second = first.copy()
        state = random.getstate()
        try:
            for _ in range(100):
                left.mutate(first)
                right.mutate(second)
                assert_equal(first, second)
                assert_true(-1 <= first["x"] <= 1)
                assert_true(1e-5 <= first["rate"] <= 0.1)
            assert_equal(random.getstate(), state)
        finally:
            random.setstate(state)
