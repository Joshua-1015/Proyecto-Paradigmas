"""Lectura de archivos CSV y Excel subidos por el usuario."""
import pandas as pd


def _separador(archivo) -> str:
    """Detecta si el CSV usa coma o punto y coma (Excel en español exporta con punto y coma)."""
    muestra = archivo.read(4096).decode("utf-8", errors="ignore").split("\n")[0]
    archivo.seek(0)
    return ";" if muestra.count(";") > muestra.count(",") else ","


def _leer_csv(archivo) -> pd.DataFrame:
    """Lee un CSV con el separador detectado, en UTF-8 o, si falla, en Latin-1."""
    separador = _separador(archivo)
    try:
        return pd.read_csv(archivo, sep=separador)
    except UnicodeDecodeError:
        archivo.seek(0)
        return pd.read_csv(archivo, sep=separador, encoding="latin-1")


def _leer_hojas(archivo) -> dict[str, pd.DataFrame]:
    """Devuelve las hojas de un archivo. Un CSV tiene una sola hoja."""
    if archivo.name.lower().endswith(".csv"):
        return {"": _leer_csv(archivo)}
    archivo.seek(0)
    return pd.read_excel(archivo, sheet_name=None)


def _nombre_unico(nombre: str, existentes: dict) -> str:
    """Evita que dos conjuntos con el mismo nombre se sobrescriban."""
    if nombre not in existentes:
        return nombre
    contador = 2
    while f"{nombre} ({contador})" in existentes:
        contador += 1
    return f"{nombre} ({contador})"


def leer_archivos(archivos) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Lee CSV y Excel y devuelve los conjuntos y los errores encontrados.

    Cada hoja de un Excel con varias hojas es un conjunto aparte, con el nombre "archivo.xlsx · Hoja".
    Los archivos que no se pueden leer o están vacíos se omiten y se reportan.

    Returns:
        Un diccionario {nombre: DataFrame} y una lista de mensajes de error.
    """
    conjuntos = {}
    errores = []
    for archivo in archivos:
        try:
            hojas = _leer_hojas(archivo)
        except Exception:  # Los archivos del usuario pueden fallar de muchas formas; el detalle técnico no es útil aquí.
            errores.append(f"No se pudo leer {archivo.name}. Verifica que sea un CSV o Excel válido.")
            continue
        for hoja, df in hojas.items():
            nombre = archivo.name if len(hojas) == 1 else f"{archivo.name} · {hoja}"
            nombre = _nombre_unico(nombre, conjuntos)
            if df.empty:
                errores.append(f"{nombre} está vacío y se omitió.")
                continue
            conjuntos[nombre] = df
    return conjuntos, errores
