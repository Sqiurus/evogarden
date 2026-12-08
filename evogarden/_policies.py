from dataclasses import dataclass
from math import inf, isfinite, ulp
from statistics import fmean

import numpy as np
from scipy.stats import shapiro


@dataclass(frozen=True)
class GapPolicy:
    """Compare each fold's increase in MAE with tolerance times its validation MAE."""

    tolerance: float = 0.02
    action: str = "exclude"
    weight: float = 1.0

    def __post_init__(self):
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        if self.action not in ("exclude", "penalize"):
            raise ValueError("action must be 'exclude' or 'penalize'")

    def assess(self, folds):
        """Return the mean adjusted validation MAE and an optional rejection reason."""
        costs = []
        for number, fold in enumerate(folds, start=1):
            limit = self.tolerance * fold.validation_mae
            excess = fold.gap - limit
            # Subtracting two rounded MAEs can leave a one-ulp excess at equality.
            rounding = ulp(max(fold.train_mae, fold.validation_mae))
            if excess > rounding:
                if self.action == "exclude":
                    reason = f"Fold {number}: MAE gap {fold.gap:g} exceeds {limit:g}."
                    return inf, reason
                costs.append(fold.validation_mae + self.weight * excess)
            else:
                costs.append(fold.validation_mae)
        return fmean(costs), None


@dataclass(frozen=True)
class ResidualNormality:
    """Reject a fold if its validation residuals fail Shapiro–Wilk at per-fold alpha."""

    alpha: float = 0.05

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be a finite significance level between 0 and 1")

    def __call__(self, fold):
        residuals = np.asarray(fold.validation_residuals, dtype=float)
        if residuals.ndim != 1 or residuals.size < 3 or not np.isfinite(residuals).all():
            return "Shapiro–Wilk requires at least three finite validation residuals."
        if np.all(residuals == residuals[0]):
            return "Shapiro–Wilk is undefined for constant validation residuals."
        p_value = shapiro(residuals).pvalue
        if p_value < self.alpha:
            return f"Shapiro–Wilk p={p_value:.6g} is below alpha={self.alpha:g}."
        return None
