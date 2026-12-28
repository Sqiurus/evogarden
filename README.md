# evogarden
Genetic algorithms for hyperparameter optimization in scikit-learn.

## Configure a search

Pass all four components to `SearchConfig` by name and include at least
one parameter in the search space.

```python
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg

config = eg.SearchConfig(
    estimator=Ridge(),
    search_space={"alpha": [0.01, 0.1, 1.0, 10.0], "fit_intercept": [True, False]},
    validation=KFold(n_splits=3),
    fitness=mean_squared_error,
)
```

`SearchConfig` stores the supplied objects by reference without fitting the
estimator or running a search.

## Build a search

```python
search = config.build(random_state=42)
```

Each call returns a new `GeneticSearchCV` with its own copy of the search
space, including nested candidate values. The estimator, validation splitter
and fitness function are kept by reference.

Constraints and callbacks start empty. Building a search stores `random_state`
(default `None`) without drawing random numbers, fitting models or scoring
candidates.

## Use the default DEAP genome

Omit `with_genome()` to derive a `DeapGenome` from the search space. Each
parameter contributes one integer gene in mapping order. A gene is a
zero-based index into that parameter's nonempty sequence of candidates.
For the space above, `[2, 1]` selects the third alpha and the second intercept
option.

```python
individual = search.genome.encode({"alpha": 1.0, "fit_intercept": False})
assert individual == [2, 1]
assert search.genome.decode(individual) == {"alpha": 1.0, "fit_intercept": False}

candidate = search.genome.individual()
params = search.genome.decode(candidate)
```

Building a search prepares the encoding without enumerating combinations.
`individual()` uses DEAP's `tools.initCycle` to sample one index per parameter
uniformly. Each search has a local generator seeded by `random_state`.
`encode()` uses the first matching candidate when values repeat.

Each individual has its own unevaluated DEAP fitness. Its single score uses
the higher-is-better convention. For a loss such as mean squared error,
assign the negative loss when scoring individuals manually.

Use `config.with_genome(custom_genome)` to supply your own representation by
reference. Call `config.with_genome()` to restore automatic encoding for
future builds. To change an existing search's space or seed, use
`search.set_params(...)` so the automatic genome is rebuilt.

## Set the population size and number of generations

The defaults are `population_size=8` and `generations=5`. To change them,
pass both values as positive integers by name.

```python
search = config.with_parameters(population_size=20, generations=10).build(random_state=42)
```

`with_parameters` updates and returns the same `SearchConfig`. The new values
apply to subsequent builds and leave previously built searches unchanged.
