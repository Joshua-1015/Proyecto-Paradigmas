"""Limpieza básica del conjunto de datos antes del análisis."""
import pandas as pd


def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aplica limpieza básica y describe cada cambio realizado.

    Quita espacios sobrantes, convierte textos vacíos en nulos, elimina columnas y
    filas completamente vacías y quita las filas duplicadas.

    Returns:
        El DataFrame limpio y la lista de cambios en lenguaje natural.
    """
    cambios = []
    limpio = df.copy()

    nombres = [str(columna).strip() for columna in limpio.columns]
    if nombres != [str(columna) for columna in limpio.columns]:
        cambios.append("Se quitaron espacios sobrantes en los nombres de las columnas.")
    limpio.columns = nombres

    columnas_antes = limpio.shape[1]
    limpio = limpio.dropna(axis=1, how="all")
    if limpio.shape[1] < columnas_antes:
        cambios.append(f"Se eliminaron {columnas_antes - limpio.shape[1]} columnas completamente vacías.")

    filas_antes = len(limpio)
    limpio = limpio.dropna(how="all")
    if len(limpio) < filas_antes:
        cambios.append(f"Se eliminaron {filas_antes - len(limpio)} filas completamente vacías.")

    celdas_vacias = 0
    for columna in limpio.columns:
        serie = limpio[columna]
        if pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie):
            texto = serie.astype("string").str.strip()
            celdas_vacias += int((texto == "").sum())
            limpio[columna] = texto.replace("", pd.NA)
    if celdas_vacias:
        cambios.append(f"Se convirtieron {celdas_vacias} celdas con solo espacios o vacías en nulos.")

    duplicadas = int(limpio.duplicated().sum())
    if duplicadas:
        limpio = limpio.drop_duplicates()
        cambios.append(f"Se eliminaron {duplicadas} filas duplicadas.")

    if not cambios:
        cambios.append("El archivo no necesitó limpieza.")
    return limpio, cambios
