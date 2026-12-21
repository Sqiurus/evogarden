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
