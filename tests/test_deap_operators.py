"""Integration checks against the installed DEAP operators."""

import pickle
from random import Random
from unittest.mock import patch

from deap import tools
from deap.tools import crossover, mutation, selection
from nose.tools import assert_equal, assert_is

import evogarden as eg


class TestDeapOperators:
    def test_one_local_stream_matches_native_deap_across_operations(self):
        space = {"flag": eg.Boolean(), "x": eg.Real(0, 1)}
        genome = eg.DeapGenome(space, random_state=42)
        population = [genome.individual() for _ in range(4)]
        for i, individual in enumerate(population):
            individual.update(flag=bool(i % 2), x=0.25 + i / 10)
            individual.fitness.values = (i,)

        # Run native DEAP on the same seed and on values away from the bounds.
        reference = Random(9)
        with (
            patch.object(selection, "random", reference),
            patch.object(crossover, "random", reference),
            patch.object(mutation, "random", reference),
        ):
            expected = tools.selTournament(population, k=2, tournsize=2)
            left, right = tools.cxUniform(
                *[[p["flag"], p["x"]] for p in expected], indpb=0.5
            )
            (bits,) = tools.mutFlipBit([left[0]], indpb=0.5)
            (values,) = tools.mutGaussian([left[1]], mu=0.0, sigma=0.1, indpb=0.5)

        rng = Random(9)
        operators = eg.GeneticOperators(space, random_state=rng)
        parents = operators.select(population, k=2, tournsize=2)
        for actual, winner in zip(parents, expected):
            assert_is(actual, winner)
        first, second = operators.reproduce(*parents)
        assert_equal(first, dict(zip(space, left)))
        assert_equal(second, dict(zip(space, right)))
        operators.mutate(first, indpb=0.5)
        assert_equal(first, {"flag": bits[0], "x": values[0]})
        assert_equal(rng.getstate(), reference.getstate())

    def test_serialized_operators_resume_their_own_random_stream(self):
        space = {"x": eg.Real(0, 1)}
        operators = eg.GeneticOperators(space, random_state=42)
        individual = {"x": 0.5}
        operators.mutate(individual)
        restored = pickle.loads(pickle.dumps(operators))

        assert_equal(
            operators.mutate(individual.copy()),
            restored.mutate(individual.copy()),
        )
