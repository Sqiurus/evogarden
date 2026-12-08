from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.utils.validation import column_or_1d


@dataclass(frozen=True)
class FoldResult:
    train_mae: float
    validation_mae: float
    validation_residuals: tuple[float, ...]

    @property
    def gap(self):
        """Signed increase in MAE from training to validation, in target units."""
        return self.validation_mae - self.train_mae

    @property
    def relative_gap(self):
        """Positive increase as a fraction of validation MAE."""
        if self.validation_mae == 0:
            return 0.0
        return max(0.0, self.gap) / self.validation_mae


def take_rows(data, indices):
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    if isinstance(data, (list, tuple)):
        return np.asarray(data)[indices]
    return data[indices]


def evaluate_regression(estimator, X, y, folds):
    """Evaluate a fresh clone on each pair of training and calibration indices."""
    y = column_or_1d(y)
    results = []
    for train, validation in folds:
        X_train = take_rows(X, train)
        model = clone(estimator).fit(X_train, y[train])
        train_predictions = model.predict(X_train)
        predictions = column_or_1d(model.predict(take_rows(X, validation)))
        results.append(FoldResult(
            train_mae=float(mean_absolute_error(y[train], train_predictions)),
            validation_mae=float(mean_absolute_error(y[validation], predictions)),
            validation_residuals=tuple((y[validation] - predictions).tolist()),
        ))
    return tuple(results)
