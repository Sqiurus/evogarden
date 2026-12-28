# evogarden
Genetic algorithms for hyperparameter optimization in scikit-learn.

## Configure a search

Pass all four components to `SearchConfig` by name. Include at least one
estimator parameter and give each parameter a typed domain. Wrap a fixed
list of choices in `Categorical`. Bare lists are rejected.

```python
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg

config = eg.SearchConfig(
    estimator=Ridge(),
    search_space={
        "alpha": eg.Categorical([0.01, 0.1, 1.0, 10.0]),
        "fit_intercept": eg.Boolean(),
    },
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

`build()` checks parameter names against `estimator.get_params(deep=True)`,
including nested names such as `model__alpha`. It checks that the validation
splitter has a callable `split` method, that constraints and callbacks are
callable, and that `fitness` accepts `(y_true, y_pred)` when its signature is
available. A supplied `DeapGenome` must use the same parameter names and
produce only values allowed by the search space.

Population size and generations must be positive integers. If you set DEAP's
`cxpb` or `mutpb` with `functools.partial`, each probability must lie in
`[0, 1]`. A failed build raises `TypeError` for incorrect types or `ValueError`
for invalid values and combinations. You can correct the configuration and
call `build()` again.

Building a search stores `random_state` (default `None`) without drawing
random numbers, fitting models or scoring candidates.

Constraints and callbacks start empty. Use `config.with_constraints(constraints)`
and `config.with_callbacks(callbacks)` to configure them before calling `build()`.
Each method returns the same `SearchConfig` and replaces its collection in the
supplied order. Pass `[]` to clear that collection. Editing the original lists
later leaves the configuration unchanged. Neither configuring nor building a
search runs the constraints or callbacks.

## Generate and mutate an individual

Omit `with_genome()` to derive a `DeapGenome` from the search space.
`build()` also configures `search.operators`, an instance of
`GeneticOperators` that uses the same domains and local random generator.
Each individual is a dictionary of parameter names and actual values.
Pass it directly to an estimator constructor or to `set_params()`.

```python
individual = search.genome.individual()
model = Ridge(**individual)
assert model.alpha == individual["alpha"]
assert not individual.fitness.valid

search.operators.mutate(individual, indpb=0.5)
model.set_params(**individual)
```

Building a search does not enumerate combinations. Each call to
`individual()` samples one value per parameter. Set `random_state` when
building the search to reproduce the sequence of samples and genetic operations.

Each individual stores its DEAP fitness in a separate `.fitness` attribute,
so `**individual` passes only estimator parameters. Its single score uses
the higher-is-better convention. For a loss such as mean squared error,
assign the negative loss when scoring individuals manually.

Use `config.with_genome(custom_genome)` to supply your own representation by
reference. Call `config.with_genome()` to restore the default genome for
future builds. To change an existing search's space or seed, use
`search.set_params(...)` to refresh the automatic genome and operators.

## Choose how each parameter varies

You can also construct `DeapGenome` and `GeneticOperators` directly from
the same space. Each domain samples uniformly on its own scale. For example,
`LogReal(1e-5, 1e-1)` gives each power-of-ten interval equal probability.

```python
from sklearn.neural_network import MLPRegressor

import evogarden as eg

space = {
    "activation": eg.Categorical(["relu", "tanh", "logistic"]),
    "early_stopping": eg.Boolean(),
    "max_iter": eg.Integer(100, 500),
    "beta_1": eg.Real(0.8, 0.99),
    "learning_rate_init": eg.LogReal(1e-5, 1e-1),
}
genome = eg.DeapGenome(space, random_state=42)
operators = eg.GeneticOperators(space, random_state=7)
individual = genome.individual()
operators.mutate(individual, indpb=0.3)
model = MLPRegressor(**individual)
```

| Domain | Stored value | Mutation when selected |
| --- | --- | --- |
| `Categorical(choices)` | One of the supplied choices | Choose uniformly among alternatives. A single choice stays fixed. |
| `Boolean()` | `True` or `False` | Switch to the other value. |
| `Integer(low, high)` | Integer, both bounds inclusive | Step by −1 or +1 with equal probability. Stay put if the step crosses a bound. |
| `Real(low, high)` | Float in the interval | Add Gaussian noise and reflect at the bounds. |
| `LogReal(low, high)` | Positive float in the original units | Apply the Gaussian rule in natural log space and convert back. |

EvoGarden uses DEAP's `mutFlipBit` for booleans and `mutGaussian` for real
values. Gaussian steps have a standard deviation of 10% of the interval width
on the sampling scale. `mutate()` selects each parameter independently with probability
`indpb`, defaulting to `1 / len(individual)`. It updates the individual in
place, invalidates its fitness if any value changed, and returns the DEAP
tuple `(individual,)`.

## Select parents and produce offspring

Assign each individual a fitness before selection. This example uses
illustrative scores in place of model evaluation.

```python
population = [search.genome.individual() for _ in range(4)]
for individual, score in zip(population, [0.72, 0.85, 0.79, 0.81]):
    individual.fitness.values = (score,)

operators = search.operators
parents = operators.select(population, k=2, tournsize=3)
children = operators.reproduce(*parents, indpb=0.5)
for child in children:
    operators.mutate(child)
```

`select` uses DEAP's `selTournament` to run `k` tournaments.
Each tournament draws `tournsize` candidates
(default 3) with replacement and returns a reference to the one with the best
DEAP fitness. The same parent can win twice.

`reproduce` aligns both parents' values in search-space order and passes those
lists to DEAP's `cxUniform`. Each pair of values swaps with probability `indpb`
(default 0.5). EvoGarden returns two independent children and leaves both
parents intact. Mutation is a separate step. Before the next selection,
evaluate each child for which `child.fitness.valid` is false.

## Set the population size and number of generations

The defaults are `population_size=8` and `generations=5`. To change them,
pass both values as positive integers by name.

```python
search = config.with_parameters(population_size=20, generations=10).build(random_state=42)
```

`with_parameters` updates and returns the same `SearchConfig`. The new values
apply to subsequent builds and leave previously built searches unchanged.
