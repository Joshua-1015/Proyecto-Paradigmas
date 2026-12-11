"""Influencia combinada de varias variables sobre una variable numérica (relaciones multivariadas).

Un modelo de Random Forest aprende a predecir la variable objetivo a partir de las demás.
La calidad de la predicción (R², validada con validación cruzada) indica cuánta variación
explican juntas, y la importancia por permutación indica qué variable pesa más.
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score

MINIMO_FILAS = 30
R2_MINIMO = 0.2  # Por debajo de esto, las variables no explican lo suficiente para reportarse.
MAXIMO_VARIABLES_RESULTADO = 3


def explicacion_conjunta(
    df: pd.DataFrame, objetivo: str, predictores_numericos: list[str], predictores_categoricos: list[str]
) -> dict | None:
    """Mide cuánto explican juntas las variables predictoras sobre el objetivo.

    Returns:
        Un diccionario con el R² en porcentaje y las variables más influyentes, o None si no
        hay suficiente información o el poder explicativo es bajo.
    """
    predictores = [*predictores_numericos, *predictores_categoricos]
    if not predictores:
        return None
    datos = df[[objetivo, *predictores]].dropna()
    if len(datos) < MINIMO_FILAS:
        return None

    X = datos[predictores].copy()
    for columna in predictores_categoricos:
        X[columna] = X[columna].astype("category").cat.codes
    y = datos[objetivo].astype(float)

    modelo = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42)
    r2 = cross_val_score(modelo, X, y, cv=5, scoring="r2").mean()
    if r2 < R2_MINIMO:
        return None

    modelo.fit(X, y)
    importancia = permutation_importance(modelo, X, y, n_repeats=5, random_state=42).importances_mean
    ranking = pd.Series(importancia, index=predictores).sort_values(ascending=False)
    ranking = ranking[ranking > 0].head(MAXIMO_VARIABLES_RESULTADO)
    if ranking.empty:
        return None
    return {
        "objetivo": objetivo,
        "r2": round(100 * float(r2), 1),
        "variables": list(ranking.index),
    }
