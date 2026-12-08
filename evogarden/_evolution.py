"""Genetic search over finite categorical domains."""

from dataclasses import dataclass
import math
import random

from deap import base, tools


class _Cost(base.Fitness):
    weights = (-1.0,)


@dataclass
class _Candidate:
    genes: tuple
    fitness: _Cost


def evolve(choices, evaluate, *, population_size, generations, random_state, patience=None):
    """Call evaluate(params) once per visited configuration, minimizing its cost.

    Options are discrete, hashable values. The initial population is balanced
    per parameter. Each generation selects the best half as parents, performs
    uniform crossover and resamples one gene per offspring. Infinite positive
    cost discards a candidate. Return the number of offspring generations run.
    """
    if not isinstance(population_size, int) or population_size < 1:
        raise ValueError('population_size must be a positive integer')
    if not isinstance(generations, int) or generations < 0:
        raise ValueError('generations must be a nonnegative integer')
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError('patience must be a positive integer or None')
    names = tuple(choices)
    domains = [tuple(choices[name]) for name in names]
    if not domains or not all(domains):
        raise ValueError('Provide at least one parameter and one option per parameter')

    rng = random.Random(random_state)
    archive = {}

    def score(genes):
        # Some estimators distinguish count (1) from fraction (1.0).
        key = tuple((type(value), value) for value in genes)
        if key not in archive:
            cost = float(evaluate(dict(zip(names, genes))))
            if math.isnan(cost):
                raise ValueError('The evaluation cost must be a number other than NaN')
            archive[key] = _Candidate(genes, _Cost((cost,)))
        return archive[key]

    columns = []
    for domain in domains:
        repeats, remainder = divmod(population_size, len(domain))
        column = list(domain) * repeats + rng.sample(domain, remainder)
        rng.shuffle(column)
        columns.append(column)
    population = [score(genes) for genes in zip(*columns)]

    best_cost = math.inf
    stale_generations = 0
    for generation in range(generations + 1):
        survivors = [p for p in population if p.fitness.values[0] != math.inf]
        if not survivors or generation == generations:
            return generation
        parents = tools.selBest(survivors, (len(survivors) + 1) // 2)
        current_cost = parents[0].fitness.values[0]
        if current_cost < best_cost:
            best_cost = current_cost
            stale_generations = 0
        else:
            stale_generations += 1
            if stale_generations == patience:
                return generation

        population = []
        for _ in range(population_size):
            first, second = rng.choices(parents, k=2)
            genes = [rng.choice(pair) for pair in zip(first.genes, second.genes)]
            locus = rng.randrange(len(domains))
            genes[locus] = rng.choice(domains[locus])
            population.append(score(tuple(genes)))
