"""Acceptance tests for DEAP tournament selection."""

import random
from unittest.mock import patch

from deap import base
from nose.tools import assert_equal, assert_is, assert_raises

import evogarden as eg


class TestSelection:
    def setUp(self):
        self.space = {"depth": eg.Integer(1, 3)}
        self.operators = eg.GeneticOperators(self.space, random_state=17)
        genome = eg.DeapGenome(self.space, random_state=42)
        self.population = []
        for depth, score in enumerate((0.2, 0.8, 0.8), start=1):
            individual = genome.individual()
            individual["depth"] = depth
            individual.fitness.values = (score,)
            self.population.append(individual)

    def test_toolbox_selects_the_first_best_reference_in_each_tournament(self):
        toolbox = base.Toolbox()
        toolbox.register("select", self.operators.select)
        low, first, second = self.population
        draws = [low, second, first, first, low, low]

        with patch.object(random.Random, "choice", side_effect=draws) as choice:
            winners = toolbox.select(self.population, k=2)

        assert_equal(choice.call_count, 6)
        assert_equal(len(winners), 2)
        assert_is(winners[0], second)
        assert_is(winners[1], first)
        assert_equal([ind["depth"] for ind in self.population], [1, 2, 3])
        assert_equal(
            [ind.fitness.values for ind in self.population], [(0.2,), (0.8,), (0.8,)]
        )

    def test_sampling_with_replacement_allows_repeated_winners(self):
        parent = self.population[0]
        winners = self.operators.select([parent], k=4, tournsize=2)

        assert_equal(len(winners), 4)
        for winner in winners:
            assert_is(winner, parent)

    def test_single_draw_tournaments_follow_the_local_random_stream(self):
        rng = random.Random(17)
        expected = [rng.choice(self.population) for _ in range(10)]
        state = random.getstate()
        try:
            winners = self.operators.select(self.population, k=10, tournsize=1)
            assert_equal(winners, expected)
            assert_equal(random.getstate(), state)
        finally:
            random.setstate(state)

    def test_empty_population_can_only_supply_zero_winners(self):
        assert_equal(self.operators.select([], k=0), [])
        assert_equal(self.operators.select(self.population, k=0), [])
        with assert_raises(ValueError):
            self.operators.select([], k=1)

    def test_rejects_invalid_counts(self):
        for k in (-1, 1.5, True):
            with assert_raises(ValueError):
                self.operators.select(self.population, k=k)
        for size in (0, -1, 1.5, True):
            with assert_raises(ValueError):
                self.operators.select(self.population, k=1, tournsize=size)

    def test_rejects_invalid_fitness_before_drawing_any_candidates(self):
        unevaluated = eg.DeapGenome(self.space, random_state=42).individual()
        unrankable = self.population[-1]
        unrankable.fitness.values = (float("nan"),)
        with patch.object(random.Random, "choice") as choice:
            for invalid in (dict(unevaluated), unevaluated, unrankable):
                with assert_raises(ValueError):
                    self.operators.select([self.population[0], invalid], k=1)
            choice.assert_not_called()
