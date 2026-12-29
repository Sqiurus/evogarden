# EvoGarden

EvoGarden helps you tune scikit-learn models with genetic algorithms. It
samples hyperparameters from a search space and uses DEAP for selection,
crossover, and mutation.

**`GeneticSearchCV` does not yet implement `fit()`.** You control
cross-validation, scoring, and the loop over generations.

## Install

Use Python 3.10 or later. Run this command from the repository root.

```sh
python -m pip install -e .
```

## Compare Ridge models

This example varies the regularization strength (`alpha`) and whether to fit
an intercept. It compares eight initial candidates and two children on the
same three folds of scikit-learn's diabetes dataset.

```python
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import evogarden as eg

X, y = load_diabetes(return_X_y=True)
config = eg.SearchConfig(
    estimator=Ridge(),
    search_space={
        "alpha": eg.LogReal(1e-4, 10.0),
        "fit_intercept": eg.Boolean(),
    },
    validation=KFold(n_splits=3, shuffle=True, random_state=42),
    fitness=mean_squared_error,
)
search = config.build(random_state=42)


def evaluate(candidate):
    model = clone(search.estimator).set_params(**candidate)
    predictions = cross_val_predict(model, X, y, cv=search.validation)
    mse = search.fitness(y, predictions)
    candidate.fitness.values = (-mse,)  # DEAP ranks higher scores first.


population = [search.genome.individual() for _ in range(search.population_size)]
for candidate in population:
    evaluate(candidate)

parents = search.operators.select(population, k=2)
children = search.operators.reproduce(*parents)
for child in children:
    search.operators.mutate(child)
    if not child.fitness.valid:
        evaluate(child)

best = max([*population, *children], key=lambda candidate: candidate.fitness)
print(dict(best), f"MSE = {-best.fitness.values[0]:.2f}")
```

Each candidate, or [individual](evogarden/genome.py), is a dictionary of model
parameters with a separate `.fitness` attribute. The example negates mean squared
error (MSE) so the lowest error wins. With these seeds, expect `alpha` near
`0.064`, `fit_intercept=True`, and a cross-validated MSE of about `3073.06`.

## Choose a search space

Map at least one parameter name to a [domain](evogarden/space.py). Wrap fixed
choices in `eg.Categorical([0.1, 1.0, 10.0])`. Bare lists are rejected.
Each domain supports `sample(rng)` and `contains(value)`.

| Domain | Uniform sampling | Mutation when selected |
| --- | --- | --- |
| `Categorical(choices)` | One entry from a nonempty sequence | Pick a different option if available. |
| `Boolean()` | `True` or `False` | Flip the value. |
| `Integer(low, high)` | Integers including both endpoints | Step by ±1 with equal probability. Reject out-of-bounds steps. |
| `Real(low, high)` | Linear scale | Add Gaussian noise and reflect at the bounds. |
| `LogReal(low, high)` | Natural log scale | Apply the same Gaussian step in log space, then convert back. |

`Real` and `LogReal` require finite bounds with `low < high`. Gaussian steps
have a standard deviation of 10% of the interval width on the sampling scale.
`LogReal` also requires `low > 0` and gives each order of magnitude equal weight.
For example, `LogReal(0.01, 1)` is equally likely to draw above or below `0.1`.

## Work with genetic operators

`search.genome.individual()` samples one value per parameter without enumerating
combinations. The [operators](evogarden/genetic_operators.py) validate keys and
values against the search space.

- `select(population, k, tournsize=3)` runs `k` tournaments. Each draws
  `tournsize` candidates with replacement and returns a reference to the best.
  A parent can win twice. Missing scores and `NaN` are rejected.
- `reproduce(parent1, parent2, indpb=0.5)` swaps matching parameters by name,
  each with probability `indpb`. It returns two independent children and leaves
  both parents intact.
- `mutate(individual, indpb=None)` updates the individual in place and returns
  `(individual,)`. The default probability per parameter is `1 / len(individual)`.

Both crossover and mutation accept `indpb` in `[0, 1]` and invalidate the score
when parameters change. Reevaluate any unscored candidates before selection.

You can also use `eg.DeapGenome(space)` and `eg.GeneticOperators(space)`
independently of `SearchConfig`.

## Configure a search

Pass all four [`SearchConfig`](evogarden/search_config.py) arguments by name.
`build()` checks parameter names against `estimator.get_params(deep=True)`,
including pipeline names such as `model__alpha`. It also checks that
`validation.split` is callable and that `fitness` accepts `(y_true, y_pred)`
when its signature is available.

Chain `with_*` methods to update the same configuration for future builds.

| Example | Effect |
| --- | --- |
| `with_parameters(population_size=20, generations=10)` | Override the defaults of 8 individuals and 5 generations. Both counts must be positive integers. |
| `with_genome(genome)` | Use a custom genome. A `DeapGenome` must match the keys and sample only allowed values. Use `with_genome()` to reset. |
| `with_algorithm(algorithm)` | Store an algorithm. For `functools.partial`, `build()` checks that supplied `cxpb` and `mutpb` are in `[0, 1]`. |
| `with_constraints(checks)` | Replace candidate checks in the given order. |
| `with_callbacks(callbacks)` | Replace callbacks in the given order. |

Pass `[]` to clear constraints or callbacks. `build()` verifies that each is
callable without running them or the algorithm.

### Reproducibility

Each `build()` deep-copies the search space and keeps user-supplied components
by reference. The default genome and operators share a local random generator.
To reproduce their draws, use the same seed and call order. Seed randomized
estimators and splitters separately.

The search supports scikit-learn's `clone`, `get_params()`, and `set_params()`.
Changing the seed or space with `set_params()` rebuilds the operators and
automatic genome. A custom genome retains its own state. Use
`search.set_params(genome=None)` to restore the automatic genome.

## Run the tests

```sh
python -m pip install -e ".[test]"
python -m nose
```

The [test suite](tests/) reports coverage for the package.

## License

[MIT](LICENSE)
