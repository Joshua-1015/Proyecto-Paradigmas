"""Dependencia entre variables categóricas y numéricas.

Mide qué parte de la variación de una variable numérica se explica por una categoría,
con eta cuadrada (η²): 0 significa que la categoría no explica nada y 1 que la explica por completo.
"""
import numpy as np
import pandas as pd


def eta_cuadrado(df: pd.DataFrame, categorica: str, numerica: str) -> float:
    """Proporción de la variación de `numerica` que explica `categorica`."""
    datos = df[[categorica, numerica]].dropna()
    if len(datos) < 3 or datos[categorica].nunique() < 2:
        return np.nan
    promedio_general = datos[numerica].mean()
    variacion_total = ((datos[numerica] - promedio_general) ** 2).sum()
    if variacion_total == 0:
        return np.nan
    promedio_grupo = datos.groupby(categorica)[numerica].transform("mean")
    variacion_entre_grupos = ((promedio_grupo - promedio_general) ** 2).sum()
    return float(variacion_entre_grupos / variacion_total)


def tabla_dependencias(
    df: pd.DataFrame, categoricas: list[str], numericas: list[str], umbral: float = 0.10
) -> pd.DataFrame:
    """Pares categórica-numérica en los que la categoría explica al menos `umbral` de la variación.

    Returns:
        Un DataFrame ordenado de mayor a menor explicación, con la columna 'explica (%)'.
    """
    filas = []
    for categorica in categoricas:
        for numerica in numericas:
            eta2 = eta_cuadrado(df, categorica, numerica)
            if not np.isnan(eta2) and eta2 >= umbral:
                filas.append({"categórica": categorica, "numérica": numerica, "explica (%)": round(100 * eta2, 1)})
    tabla = pd.DataFrame(filas, columns=["categórica", "numérica", "explica (%)"])
    return tabla.sort_values("explica (%)", ascending=False).reset_index(drop=True)
