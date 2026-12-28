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
    search_space={"alpha": [0.1, 1.0]},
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

## Set the population size and number of generations

The defaults are `population_size=8` and `generations=5`. To change them,
pass both values as positive integers by name.

```python
search = config.with_parameters(population_size=20, generations=10).build(random_state=42)
```

`with_parameters` updates and returns the same `SearchConfig`. The new values
apply to subsequent builds and leave previously built searches unchanged.
