"""Estadísticas descriptivas de las variables."""
import pandas as pd


def resumen_general(df: pd.DataFrame) -> dict[str, int]:
    """Cifras generales del conjunto de datos."""
    return {
        "filas": len(df),
        "columnas": df.shape[1],
        "valores_nulos": int(df.isna().sum().sum()),
        "filas_duplicadas": int(df.duplicated().sum()),
    }


def descriptivas_numericas(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Promedio, mediana, desviación, mínimo, máximo y cuartiles por columna."""
    if not columnas:
        return pd.DataFrame()
    tabla = df[columnas].describe().T
    tabla["mediana"] = df[columnas].median()
    tabla["nulos"] = df[columnas].isna().sum()
    return tabla[["count", "nulos", "mean", "mediana", "std", "min", "max"]].rename(
        columns={"count": "válidos", "mean": "promedio", "std": "desv. estándar"}
    )


def descriptivas_categoricas(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Número de categorías, categoría más frecuente y su proporción."""
    filas = []
    for columna in columnas:
        serie = df[columna].dropna()
        if serie.empty:
            continue
        frecuencias = serie.value_counts()
        filas.append(
            {
                "variable": columna,
                "categorías": serie.nunique(),
                "más frecuente": frecuencias.index[0],
                "proporción más frecuente": round(frecuencias.iloc[0] / len(serie), 3),
            }
        )
    return pd.DataFrame(filas)


def resumen_logicas(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Porcentaje de valores verdaderos y falsos por variable lógica."""
    filas = []
    for columna in columnas:
        serie = df[columna].dropna()
        if serie.empty:
            continue
        verdaderos = 100 * serie.astype(bool).mean()
        filas.append(
            {
                "variable": columna,
                "verdaderos (%)": round(verdaderos, 1),
                "falsos (%)": round(100 - verdaderos, 1),
            }
        )
    return pd.DataFrame(filas)
