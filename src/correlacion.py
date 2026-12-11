"""Correlaciones entre variables numéricas."""
import numpy as np
import pandas as pd


def matriz_correlacion(df: pd.DataFrame, columnas: list[str], metodo: str = "pearson") -> pd.DataFrame:
    """Matriz de correlación con método 'pearson' o 'spearman'."""
    return df[columnas].corr(method=metodo)


def pares_fuertes(matriz: pd.DataFrame, umbral: float = 0.7) -> pd.DataFrame:
    """Pares de variables cuya correlación absoluta supera el umbral.

    Returns:
        Un DataFrame ordenado de mayor a menor correlación absoluta.
    """
    columnas = list(matriz.columns)
    filas = []
    for i, primera in enumerate(columnas):
        for segunda in columnas[i + 1 :]:
            r = matriz.loc[primera, segunda]
            if not np.isnan(r) and abs(r) >= umbral:
                filas.append({"variable 1": primera, "variable 2": segunda, "r": round(r, 3)})
    tabla = pd.DataFrame(filas, columns=["variable 1", "variable 2", "r"])
    return tabla.reindex(tabla["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
