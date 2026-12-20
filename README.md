# evogarden
Genetic algorithms for hyperparameter optimization in scikit-learn.

## Configure a search

Pass all four components to `SearchConfig` by name.

```python
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from evogarden import SearchConfig

config = SearchConfig(
    estimator=Ridge(),
    search_space={"alpha": [0.1, 1.0]},
    validation=KFold(n_splits=3),
    fitness=mean_squared_error,
)
```

`SearchConfig` stores the supplied objects by reference without fitting the
estimator or running a search.
