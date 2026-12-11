"""Convierte los resultados del análisis en frases comprensibles."""
import numpy as np
import pandas as pd


def _unir(elementos: list[str]) -> str:
    """Une nombres en español: 'a', 'a y b' o 'a, b y c'."""
    if len(elementos) <= 1:
        return "".join(elementos)
    return ", ".join(elementos[:-1]) + " y " + elementos[-1]


def _fuerza(r: float) -> str:
    """Describe la intensidad de una correlación."""
    magnitud = abs(r)
    if magnitud >= 0.9:
        return "muy fuerte"
    if magnitud >= 0.7:
        return "fuerte"
    if magnitud >= 0.5:
        return "moderada"
    return "débil"


def frase_nulos(resumen: dict[str, int]) -> str:
    """Advierte sobre la calidad de los datos."""
    if resumen["valores_nulos"] == 0:
        return "El conjunto de datos no tiene valores nulos."
    return f"El conjunto de datos tiene {resumen['valores_nulos']} valores nulos que conviene revisar."


def frase_influencia(resultado: dict) -> str:
    """Explica qué variables, juntas, explican una variable numérica."""
    variables = resultado["variables"]
    return (
        f"Juntas, {_unir(variables)} explican aproximadamente el {resultado['r2']:.0f}% de la variación "
        f"de {resultado['objetivo']}. La más influyente es {variables[0]}."
    )


def frases_dependencia(tabla: pd.DataFrame) -> list[str]:
    """Indica cuánto explica una categoría la variación de una variable numérica."""
    return [
        f"La variable {fila['categórica']} explica un {fila['explica (%)']:.0f}% de la variación en {fila['numérica']}."
        for _, fila in tabla.iterrows()
    ]


def frases_correlacion(pares: pd.DataFrame) -> list[str]:
    """Una frase por cada par de variables fuertemente correlacionadas."""
    frases = []
    for _, fila in pares.iterrows():
        sentido = "positiva" if fila["r"] > 0 else "negativa"
        frases.append(
            f"Existe una correlación {_fuerza(fila['r'])} {sentido} (r={fila['r']:.2f}) "
            f"entre {fila['variable 1']} y {fila['variable 2']}."
        )
    return frases


def frases_atipicos(resumen: pd.DataFrame) -> list[str]:
    """Indica qué variables tienen un porcentaje relevante de atípicos."""
    frases = []
    for _, fila in resumen.iterrows():
        porcentaje = fila["atípicos IQR (%)"]
        if porcentaje > 0:
            frases.append(
                f"El {porcentaje:.1f}% de los registros de {fila['variable']} son valores atípicos según el criterio IQR."
            )
    return frases


def frases_tendencia(tabla: pd.DataFrame) -> list[str]:
    """Describe cómo cambia cada variable numérica a lo largo del tiempo."""
    frases = []
    for _, fila in tabla.iterrows():
        verbo = "aumentó" if fila["cambio (%)"] >= 0 else "disminuyó"
        frases.append(
            f"{fila['variable']} {verbo} {abs(fila['cambio (%)']):.1f}% entre {fila['inicio']} y {fila['fin']} "
            f"(promedio mensual)."
        )
    return frases


def frases_logicas(resumen: pd.DataFrame) -> list[str]:
    """Indica la proporción de valores verdaderos de cada variable lógica."""
    return [
        f"El {fila['verdaderos (%)']:.1f}% de los registros de {fila['variable']} son verdaderos."
        for _, fila in resumen.iterrows()
    ]


def frase_clusters(puntajes: dict[int, float], k_elegido: int, variables: list[str]) -> str:
    """Resume los grupos de K-means y qué tan bien separados están."""
    calidad = puntajes.get(k_elegido, 0)
    if calidad >= 0.5:
        separacion = "bien definidas"
    elif calidad >= 0.25:
        separacion = "moderadamente separadas"
    else:
        separacion = "poco separadas"
    agrupacion = "agrupación principal" if k_elegido == 1 else "agrupaciones principales"
    return (
        f"Se detectaron {k_elegido} {agrupacion} entre los registros según {_unir(variables)}, "
        f"{separacion} (silueta = {calidad:.2f})."
    )


def frase_dbscan(etiquetas: np.ndarray, variables: list[str]) -> str:
    """Resume los grupos de DBSCAN y el porcentaje de registros sin grupo."""
    grupos = len(set(etiquetas) - {-1})
    ruido = 100 * np.mean(etiquetas == -1)
    agrupacion = "agrupación" if grupos == 1 else "agrupaciones"
    return (
        f"DBSCAN detectó {grupos} {agrupacion} entre los registros según {_unir(variables)}, "
        f"y el {ruido:.1f}% de los registros no encaja en ninguna."
    )
