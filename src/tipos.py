"""Detección automática del tipo de cada columna."""
import pandas as pd

# Proporción mínima de valores que deben poder convertirse para cambiar el tipo.
UMBRAL_CONVERSION = 0.9

PATRON_MILES = r"^-?\d{1,3}(,\d{3})+(\.\d+)?$"
PATRON_DECIMAL_COMA = r"^-?\d+,\d{1,2}$"
VALORES_VERDADEROS = {"sí", "si", "true", "verdadero", "yes", "y"}
VALORES_FALSOS = {"no", "false", "falso", "n"}


def _a_booleano(valor) -> object:
    """Convierte un texto como 'Sí' o 'No' en True o False."""
    if pd.isna(valor):
        return pd.NA
    return valor in VALORES_VERDADEROS


def _a_numero(serie: pd.Series) -> pd.Series:
    """Convierte texto a número, respetando coma de miles (1,200.5) o coma decimal (12,5)."""
    texto = serie.astype("string").str.strip()
    no_nulos = texto.dropna()
    if len(no_nulos) and no_nulos.str.match(PATRON_MILES).mean() >= UMBRAL_CONVERSION:
        texto = texto.str.replace(",", "", regex=False)
    elif len(no_nulos) and no_nulos.str.match(PATRON_DECIMAL_COMA).mean() >= UMBRAL_CONVERSION:
        texto = texto.str.replace(",", ".", regex=False)
    return pd.to_numeric(texto, errors="coerce")


def _a_fecha(serie: pd.Series, dia_primero: bool) -> pd.Series:
    """Convierte texto a fechas, con día o mes primero según el formato."""
    return pd.to_datetime(serie, errors="coerce", format="mixed", dayfirst=dia_primero)


def _proporcion_fechas(serie: pd.Series) -> float:
    """Proporción de valores que se pueden leer como fecha, probando ambos órdenes."""
    return max(_a_fecha(serie, dia_primero).notna().mean() for dia_primero in (True, False))


def _clasificar_columna(serie: pd.Series) -> tuple[str, pd.Series]:
    """Devuelve el tipo de una columna y la serie ya convertida a ese tipo."""
    no_nulos = serie.dropna()
    if no_nulos.empty:
        return "vacía", serie
    if pd.api.types.is_bool_dtype(no_nulos):
        return "lógica", serie
    if pd.api.types.is_numeric_dtype(no_nulos):
        return "numérica", serie
    if pd.api.types.is_datetime64_any_dtype(no_nulos):
        return "temporal", serie

    # Texto que en realidad son Sí/No o True/False.
    textos = no_nulos.astype("string").str.strip().str.lower()
    if textos.isin(VALORES_VERDADEROS | VALORES_FALSOS).mean() >= UMBRAL_CONVERSION:
        convertida = serie.astype("string").str.strip().str.lower().map(_a_booleano).astype("boolean")
        return "lógica", convertida

    # Texto que en realidad son números, p. ej. "350" o "1,200.50" (coma como separador de miles).
    numeros = _a_numero(no_nulos)
    if numeros.notna().mean() >= UMBRAL_CONVERSION:
        return "numérica", _a_numero(serie)

    # Texto que en realidad son fechas, p. ej. "2024-03-15" o "15/03/2024".
    if _proporcion_fechas(no_nulos) >= UMBRAL_CONVERSION:
        dia_primero = _a_fecha(no_nulos, True).notna().mean() > _a_fecha(no_nulos, False).notna().mean()
        return "temporal", _a_fecha(serie, dia_primero)

    texto = serie.astype("string")
    # Casi todos los valores son distintos (p. ej. nombres o códigos): es un identificador, no una categoría.
    if len(no_nulos) > 20 and no_nulos.nunique() >= UMBRAL_CONVERSION * len(no_nulos):
        return "identificador", texto
    return "categórica", texto


def detectar_tipos(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Clasifica las columnas y devuelve una copia convertida junto con los tipos.

    Returns:
        Un DataFrame con las columnas convertidas y un diccionario {columna: tipo}.
    """
    convertido = df.copy()
    tipos = {}
    for columna in df.columns:
        tipo, serie = _clasificar_columna(df[columna])
        tipos[columna] = tipo
        convertido[columna] = serie
    return convertido, tipos


def columnas_de_tipo(tipos: dict[str, str], tipo: str) -> list[str]:
    """Lista las columnas que tienen un tipo específico."""
    return [columna for columna, valor in tipos.items() if valor == tipo]
