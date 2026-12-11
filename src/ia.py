"""Análisis inteligente sin costo: prioriza hallazgos y redacta un resumen en lenguaje sencillo.

Todo corre en tu computadora. Usa puntajes de importancia y reglas de interpretación sobre los
resultados de los demás módulos; no envía datos a ningún servicio externo.
"""
from dataclasses import dataclass

import pandas as pd

from src import insights


@dataclass
class Hallazgo:
    """Un resultado del análisis con su importancia y una recomendación."""

    tipo: str
    texto: str
    importancia: float  # De 0 a 100. Es una heurística para ordenar, no una probabilidad.
    recomendacion: str


def nivel(importancia: float) -> str:
    """Etiqueta legible de la importancia."""
    if importancia >= 70:
        return "Alta"
    if importancia >= 40:
        return "Media"
    return "Baja"


def hallazgo_influencia(resultado: dict) -> Hallazgo:
    """Convierte una explicación conjunta en un hallazgo."""
    return Hallazgo(
        "influencia",
        insights.frase_influencia(resultado),
        resultado["r2"],
        f"Al planear {resultado['objetivo']}, enfócate primero en {resultado['variables'][0]}.",
    )


def construir_hallazgos(
    nulos_pct: float,
    dependencias: pd.DataFrame,
    pares: pd.DataFrame,
    atipicos: pd.DataFrame,
    tendencias: pd.DataFrame,
    logicas: pd.DataFrame,
    frase_grupos: str | None,
    silueta: float | None,
    influencias: list[Hallazgo] | None = None,
) -> list[Hallazgo]:
    """Reúne los resultados del análisis, los ordena por importancia y agrega recomendaciones."""
    hallazgos = list(influencias or [])

    if nulos_pct > 0:
        hallazgos.append(
            Hallazgo(
                "calidad",
                f"El {nulos_pct:.1f}% de las celdas del conjunto están vacías.",
                min(100, nulos_pct * 3),
                "Revisa la fuente de los datos y decide si conviene completar o descartar esos valores.",
            )
        )

    for texto, (_, fila) in zip(insights.frases_dependencia(dependencias), dependencias.iterrows()):
        hallazgos.append(
            Hallazgo(
                "dependencia",
                texto,
                fila["explica (%)"],
                f"Usa «{fila['categórica']}» como factor clave al analizar {fila['numérica']} y compara sus niveles.",
            )
        )

    for texto, (_, fila) in zip(insights.frases_correlacion(pares), pares.iterrows()):
        hallazgos.append(
            Hallazgo(
                "correlación",
                texto,
                abs(fila["r"]) * 100,
                f"Vigila {fila['variable 1']} y {fila['variable 2']} juntas. Una correlación no prueba que una cause la otra.",
            )
        )

    con_atipicos = atipicos[atipicos["atípicos IQR (%)"] > 0]
    for texto, (_, fila) in zip(insights.frases_atipicos(con_atipicos), con_atipicos.iterrows()):
        hallazgos.append(
            Hallazgo(
                "atípico",
                texto,
                min(100, fila["atípicos IQR (%)"] * 10),
                "Revisa esos registros: pueden ser errores de captura o casos reales que requieren atención.",
            )
        )

    for texto, (_, fila) in zip(insights.frases_tendencia(tendencias), tendencias.iterrows()):
        hallazgos.append(
            Hallazgo(
                "tendencia",
                texto,
                min(100, abs(fila["cambio (%)"])),
                "Toma en cuenta esta dirección al planear presupuestos o metas.",
            )
        )

    for texto, (_, fila) in zip(insights.frases_logicas(logicas), logicas.iterrows()):
        hallazgos.append(
            Hallazgo(
                "lógica",
                texto,
                abs(fila["verdaderos (%)"] - 50) * 2,
                "Si una opción domina, tus decisiones dependerán mucho de ella; revisa también la minoritaria.",
            )
        )

    if frase_grupos and silueta is not None:
        hallazgos.append(
            Hallazgo(
                "grupos",
                frase_grupos,
                silueta * 100,
                "Diseña acciones distintas para cada grupo y revisa el perfil promedio de cada uno.",
            )
        )

    return sorted(hallazgos, key=lambda hallazgo: hallazgo.importancia, reverse=True)


def redactar_resumen(nombre: str, hallazgos: list[Hallazgo], filas: int, conteo_tipos: dict[str, int]) -> str:
    """Arma un resumen en Markdown con ejecutivo, prioridades, acciones y precauciones."""
    tipos_texto = ", ".join(f"{cantidad} {tipo}" for tipo, cantidad in conteo_tipos.items() if cantidad)
    introduccion = f"Revisé «{nombre}» con {filas:,} registros ({tipos_texto})."

    if not hallazgos:
        return (
            f"{introduccion} No encontré relaciones, atípicos ni tendencias que superen los "
            "umbrales actuales. Prueba bajar los umbrales en la barra lateral."
        )

    principal = hallazgos[0].texto
    otros = " ".join(hallazgo.texto for hallazgo in hallazgos[1:3])
    ejecutivo = f"{introduccion} El hallazgo más importante es: {principal}"
    if otros:
        ejecutivo += f" También destacan: {otros}"

    ranking = "\n".join(
        f"{posicion}. **{nivel(hallazgo.importancia)}**: {hallazgo.texto}"
        for posicion, hallazgo in enumerate(hallazgos, start=1)
    )

    recomendaciones = []
    for hallazgo in hallazgos:
        if hallazgo.recomendacion not in recomendaciones:
            recomendaciones.append(hallazgo.recomendacion)

    tipos_presentes = {hallazgo.tipo for hallazgo in hallazgos}
    precauciones = ["Los resultados dependen de la calidad de los datos cargados."]
    if "correlación" in tipos_presentes:
        precauciones.append("Una correlación indica asociación, no causa.")
    if "atípico" in tipos_presentes:
        precauciones.append("Los valores atípicos pueden inflar los promedios; compara también la mediana.")

    return "\n\n".join(
        [
            f"**Resumen ejecutivo**\n\n{ejecutivo}",
            f"**Hallazgos priorizados**\n\n{ranking}",
            "**Qué hacer**\n\n" + "\n".join(f"- {accion}" for accion in recomendaciones[:3]),
            "**Precauciones**\n\n" + "\n".join(f"- {precaucion}" for precaucion in precauciones),
        ]
    )
