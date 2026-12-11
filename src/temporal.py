"""Análisis de variables temporales: tendencias mensuales."""
import pandas as pd

MINIMO_PERIODOS = 3


def serie_mensual(df: pd.DataFrame, fecha: str, numerica: str) -> pd.Series:
    """Promedio mensual de una variable numérica a lo largo del tiempo."""
    datos = df[[fecha, numerica]].dropna().sort_values(fecha).set_index(fecha)[numerica]
    return datos.resample("MS").mean().dropna()


def resumen_tendencias(df: pd.DataFrame, fechas: list[str], numericas: list[str]) -> pd.DataFrame:
    """Cambio porcentual entre el primer y el último mes de cada variable numérica."""
    filas = []
    for fecha in fechas:
        for numerica in numericas:
            serie = serie_mensual(df, fecha, numerica)
            if len(serie) < MINIMO_PERIODOS or serie.iloc[0] == 0:
                continue
            cambio = 100 * (serie.iloc[-1] - serie.iloc[0]) / abs(serie.iloc[0])
            filas.append(
                {
                    "fecha": fecha,
                    "variable": numerica,
                    "inicio": serie.index[0].strftime("%Y-%m"),
                    "fin": serie.index[-1].strftime("%Y-%m"),
                    "cambio (%)": round(cambio, 1),
                }
            )
    return pd.DataFrame(filas, columns=["fecha", "variable", "inicio", "fin", "cambio (%)"])
