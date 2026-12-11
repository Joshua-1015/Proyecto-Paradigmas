"""Detección de valores atípicos con métodos estadísticos y de machine learning."""
import pandas as pd
from sklearn.ensemble import IsolationForest


def atipicos_iqr(serie: pd.Series, factor: float = 1.5) -> pd.Series:
    """Marca como atípicos los valores fuera de [Q1 - 1.5·IQR, Q3 + 1.5·IQR]."""
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    return (serie < q1 - factor * iqr) | (serie > q3 + factor * iqr)


def atipicos_zscore(serie: pd.Series, umbral: float = 3.0) -> pd.Series:
    """Marca como atípicos los valores con |z| mayor que el umbral."""
    desviacion = serie.std()
    if desviacion == 0 or pd.isna(desviacion):
        return pd.Series(False, index=serie.index)
    z = (serie - serie.mean()) / desviacion
    return z.abs() > umbral


def atipicos_isolation_forest(df: pd.DataFrame, contaminacion: float = 0.05) -> pd.Series:
    """Marca como atípicas las filas que Isolation Forest aísla con facilidad.

    Las filas con valores nulos no se evalúan y quedan como no atípicas.
    """
    validas = df.dropna()
    marcas = pd.Series(False, index=df.index)
    if len(validas) < 10:
        return marcas
    modelo = IsolationForest(contamination=contaminacion, random_state=42)
    predicciones = modelo.fit_predict(validas)
    marcas.loc[validas.index] = predicciones == -1
    return marcas


def resumen_atipicos(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Porcentaje de valores atípicos por columna según IQR y Z-score."""
    filas = []
    for columna in columnas:
        serie = df[columna].dropna()
        if serie.empty:
            continue
        filas.append(
            {
                "variable": columna,
                "atípicos IQR (%)": round(100 * atipicos_iqr(serie).mean(), 2),
                "atípicos Z-score (%)": round(100 * atipicos_zscore(serie).mean(), 2),
            }
        )
    return pd.DataFrame(filas)
