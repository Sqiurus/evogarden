from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold, train_test_split


@dataclass(frozen=True)
class ValidationPlan:
    development_indices: np.ndarray
    test_indices: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]


def make_validation_plan(n_samples, *, random_state):
    """Build once per search. All fold indices refer to rows of the original data."""
    development, test = train_test_split(
        np.arange(n_samples), test_size=0.2, shuffle=True, random_state=random_state
    )
    # train_test_split has already shuffled the development rows.
    folds = tuple(
        (development[train], development[validation])
        for train, validation in KFold(n_splits=4).split(development)
    )
    return ValidationPlan(development, test, folds)
