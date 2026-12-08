"""Demostración reproducible: python -m examples.auto_mpg"""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

import evogarden as eg


def load_auto_mpg():
    path = Path(__file__).parent / "data" / "auto-mpg.data"
    # mpg, weight, displacement, cylinders: all four are complete in the source.
    data = np.loadtxt(path, usecols=(0, 4, 2, 1))
    return data[:, 1:], data[:, 0]


def report(label, search):
    print(f"\n{label}")
    for result in search.results_:
        print(
            f"  Intercepto={result.params['fit_intercept']!s:5}  "
            f"MAE de calibración={result.validation_mae:.3f} mpg  "
            f"brecha máxima={result.worst_relative_gap:.2%}"
        )
        if result.rejection_reason:
            print(f"    {result.rejection_reason}")
    if search.best_params_ is None:
        print("  Ninguna configuración admisible.")
    else:
        print(f"  Configuración elegida: {search.best_params_}")


def main():
    X, y = load_auto_mpg()
    print(f"Auto MPG | {len(y)} autos | predicción de millas por galón en ciudad")
    options = {"fit_intercept": eg.Choice([True, False])}
    common = eg.GeneticSearchCV(
        LinearRegression(), options, random_state=42, population_size=8, generations=3,
    ).fit(X, y)
    report("Interfaz común · exclusión al superar el 2 % en cualquier pliegue", common)

    statistical = eg.GeneticSearchCV(
        LinearRegression(), options, random_state=42, population_size=8, generations=3,
        gap_policy=eg.GapPolicy(tolerance=0.02, action="penalize", weight=1),
    ).fit(X, y)
    report("Interfaz estadística · penalización del exceso sobre el 2 %", statistical)
    if statistical.best_params_ is not None:
        print(f"  MAE de prueba de esta política: {statistical.evaluate_test():.3f} mpg")


if __name__ == "__main__":
    main()
