# evogarden
Genetic algorithms for hyperparameter optimization in scikit-learn.

EvoGarden ajusta regresores de una sola variable objetivo mediante DEAP. El
MVP acepta un diccionario de opciones discretas y evalúa cada configuración
visitada sobre las mismas cuatro particiones. Reserva el 20 % de los datos para
la prueba final y reajusta el ganador sobre el 80 % de desarrollo.

## Probarlo con autos

Ejecuta estos comandos desde la raíz del repositorio con el entorno virtual activo.

```powershell
python -m pip install -e ".[test]"
python -m nose tests
python -m examples.auto_mpg
```

La demostración usa una copia local de Auto MPG. Predice las millas por galón en
ciudad a partir del peso, la cilindrada y el número de cilindros de 398 autos.
Compara dos regresiones lineales por mínimos cuadrados, con y sin intercepto.
El espacio tiene solo dos configuraciones, lo que permite revisar cada resultado
a mano. [Datos originales y variables, UCI](https://archive.ics.uci.edu/dataset/9/auto+mpg)

Con la semilla 42, ambas configuraciones superan el 2 % en algún pliegue y la
interfaz común termina sin ganador. La segunda ejecución ilustra la penalización
opcional, elige el modelo con intercepto y mide su MAE sobre los 80 autos de prueba.

## Interfaz común

```python
import evogarden as eg
from sklearn.linear_model import LinearRegression

space = {"fit_intercept": eg.Choice([True, False])}
search = eg.GeneticSearchCV(LinearRegression(), space, random_state=42)
search.fit(X, y)

for candidate in search.results_:
    print(candidate.params, candidate.validation_mae, candidate.rejection_reason)
```

El criterio usa el error absoluto medio (MAE). Para cada pliegue se comparan
la brecha `MAE_calibración - MAE_entrenamiento` y el límite
`0.02 * MAE_calibración`. Si la brecha supera el límite en un solo pliegue,
la configuración queda excluida. La igualdad se admite. Por ejemplo, con un MAE
de calibración de 5 mpg, un MAE de entrenamiento de 4,90 pasa y uno de 4,89
descarta al candidato.

Gana el candidato admisible con menor MAE medio de calibración. Si todos quedan
excluidos, `best_params_` y `best_estimator_` valen `None`. Si hay ganador,
`predict(X_nuevo)` produce predicciones y `evaluate_test()` mide explícitamente
el MAE sobre el conjunto reservado.

## Interfaz estadística

```python
search = eg.GeneticSearchCV(
    LinearRegression(),
    space,
    gap_policy=eg.GapPolicy(tolerance=0.02, action="penalize", weight=1.0),
    constraints=[eg.ResidualNormality(alpha=0.05)],
    patience=3,
    random_state=42,
).fit(X, y)

for candidate in search.results_:
    for number, fold in enumerate(candidate.folds, start=1):
        print(number, fold.train_mae, fold.validation_mae, fold.relative_gap)
```

- Con `action="penalize"`, el coste de cada pliegue es el MAE de calibración
  más el peso multiplicado por el exceso positivo sobre el límite. El buscador
  minimiza el promedio de esos costes. `action="exclude"` aplica el descarte.
- `fold.gap` conserva la diferencia con signo, en unidades de la respuesta.
  `fold.relative_gap` expresa el incremento positivo como fracción del MAE de
  calibración. Vale cero si el error de calibración es cero. `best_gap_` recoge
  el máximo de esas fracciones para el ganador y `best_score_` es el coste
  medio del ganador con signo negativo.
- La restricción opcional de Shapiro–Wilk evalúa los residuos de calibración.
  Su nivel de significación se aplica a cada pliegue. También puedes aportar una
  función que reciba el pliegue y devuelva `None` para aceptarlo o un texto con
  la causa para rechazarlo.
- `patience` detiene la evolución tras el número indicado de generaciones sin
  mejorar el coste del mejor candidato admisible. La búsqueda conserva las
  configuraciones ya evaluadas y su diagnóstico por pliegue.
