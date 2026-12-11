"""Generación del reporte exportable en HTML."""
from html import escape

ESTILO = """
body { font-family: 'Segoe UI', sans-serif; background: #FBFAFE; color: #1F1537; margin: 40px; }
h1 { color: #6C3FC5; }
h2 { border-bottom: 2px solid #E4DCF5; padding-bottom: 6px; margin-top: 40px; }
li { margin-bottom: 8px; }
table { border-collapse: collapse; width: 100%; background: white; }
th, td { border: 1px solid #E4DCF5; padding: 6px 10px; text-align: left; }
th { background: #F1ECFA; }
"""


def generar_html(titulo: str, secciones: list[tuple[str, str]]) -> str:
    """Arma un documento HTML con una sección por cada par (título, contenido HTML)."""
    cuerpo = "".join(f"<section><h2>{escape(nombre)}</h2>{contenido}</section>" for nombre, contenido in secciones)
    return (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
        f"<title>{escape(titulo)}</title><style>{ESTILO}</style></head>"
        f"<body><h1>{escape(titulo)}</h1>{cuerpo}</body></html>"
    )


def lista_html(frases: list[str]) -> str:
    """Convierte una lista de frases en una lista HTML."""
    if not frases:
        return "<p>Sin hallazgos destacados.</p>"
    items = "".join(f"<li>{escape(frase)}</li>" for frase in frases)
    return f"<ul>{items}</ul>"
