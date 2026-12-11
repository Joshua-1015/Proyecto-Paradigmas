
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src import (
    atipicos,
    clustering,
    correlacion,
    dependencia,
    estadisticas,
    graficos,
    ia,
    influencia,
    insights,
    reporte,
    temporal,
)
from src.carga import leer_archivos
from src.limpieza import limpiar
from src.tipos import columnas_de_tipo, detectar_tipos

st.set_page_config(page_title="Análisis Inteligente de Datos", layout="wide")

ESTILO_APP = """
<style>
html, body, [class*="css"] { font-family: "Segoe UI", system-ui, sans-serif; }
.stApp {
    background:
        radial-gradient(circle at 0% 0%, #E0E7FF 0%, transparent 35%),
        radial-gradient(circle at 100% 0%, #CFFAFE 0%, transparent 30%),
        #F8FAFC;
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
.hero {
    position: relative; overflow: hidden; color: #FFFFFF;
    background: linear-gradient(120deg, #1E1B4B 0%, #312E81 55%, #155E75 100%);
    padding: 2.2rem 2.5rem; border-radius: 20px; margin-bottom: 1.6rem;
    box-shadow: 0 16px 36px rgba(30, 27, 75, 0.25);
}
.hero::after {
    content: ""; position: absolute; right: -80px; top: -90px; width: 260px; height: 260px;
    border-radius: 50%; background: rgba(255, 255, 255, 0.07);
}
.hero h1 { color: #FFFFFF; margin: 0; font-size: 2.1rem; font-weight: 700; letter-spacing: -0.4px; }
.hero p { margin: 0.45rem 0 1rem 0; color: #E0E7FF; font-size: 1.02rem; max-width: 760px; }
.etiqueta {
    display: inline-block; border: 1px solid rgba(255, 255, 255, 0.28);
    background: rgba(255, 255, 255, 0.10); color: #F1F5F9;
    padding: 3px 11px; border-radius: 6px; font-size: 0.76rem; letter-spacing: 0.3px;
    margin-right: 6px;
}
.seccion {
    font-size: 1.2rem; font-weight: 650; color: #0F172A;
    margin: 2rem 0 0.8rem 0; padding-bottom: 0.4rem; border-bottom: 1px solid #E2E8F0;
}
.hallazgo {
    display: flex; gap: 1rem; align-items: flex-start; background: #FFFFFF;
    border: 1px solid #E2E8F0; border-left: 4px solid var(--c);
    border-radius: 12px; padding: 0.95rem 1.2rem; margin-bottom: 0.7rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.hallazgo .tipo {
    min-width: 108px; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.6px;
    text-transform: uppercase; color: var(--c); padding-top: 3px;
}
.hallazgo .texto { color: #0F172A; font-size: 0.98rem; flex: 1; line-height: 1.45; }
.hallazgo .rec { color: #475569; font-size: 0.87rem; margin-top: 0.35rem; }
.nivel {
    font-size: 0.7rem; font-weight: 700; padding: 3px 10px; border-radius: 999px;
    color: var(--c); background: color-mix(in srgb, var(--c) 12%, white); white-space: nowrap;
}
.chip {
    display: inline-block; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem;
    margin: 3px; background: #EEF2FF; color: #3730A3; border: 1px solid #E0E7FF;
}
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 1rem 1.2rem; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] p { color: #64748B; font-size: 0.85rem; }
[data-testid="stMetricValue"] { color: #0F172A; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; color: #475569; }
.stTabs [aria-selected="true"] { color: #312E81 !important; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background: #312E81; }
.st-key-resumen {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #312E81;
    border-radius: 14px; padding: 1.4rem 1.6rem; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
</style>
"""

COLORES_TIPO = {
    "calidad": "#B45309",
    "dependencia": "#4338CA",
    "correlación": "#0E7490",
    "atípico": "#B91C1C",
    "tendencia": "#047857",
    "lógica": "#7C3AED",
    "grupos": "#6D28D9",
    "influencia": "#1D4ED8",
}
NOMBRES_TIPO = {
    "calidad": "Calidad de datos",
    "dependencia": "Dependencia",
    "correlación": "Correlación",
    "atípico": "Valores atípicos",
    "tendencia": "Tendencia",
    "lógica": "Variable lógica",
    "grupos": "Agrupamiento",
    "influencia": "Influencia combinada",
}


def hallazgo_html(hallazgo: ia.Hallazgo) -> str:
    """Tarjeta HTML de un hallazgo, en una sola línea para que Streamlit no la interprete como código."""
    color = COLORES_TIPO.get(hallazgo.tipo, "#312E81")
    return (
        f"<div class='hallazgo' style='--c:{color}'>"
        f"<div class='tipo'>{escape(NOMBRES_TIPO.get(hallazgo.tipo, hallazgo.tipo))}</div>"
        f"<div class='texto'>{escape(hallazgo.texto)}<div class='rec'>{escape(hallazgo.recomendacion)}</div></div>"
        f"<span class='nivel' style='--c:{color}'>{ia.nivel(hallazgo.importancia)}</span>"
        "</div>"
    )


def tabla_o_mensaje(tabla: pd.DataFrame, mensaje: str) -> str:
    """Devuelve la tabla en HTML o un mensaje si está vacía."""
    return tabla.to_html(index=False) if not tabla.empty else f"<p>{mensaje}</p>"


def seccion(titulo: str) -> None:
    """Encabezado de sección."""
    st.markdown(f"<div class='seccion'>{escape(titulo)}</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def calcular_influencias(df: pd.DataFrame, numericas: list[str], categoricas: list[str]) -> list[dict]:
    """Explicación conjunta de las primeras variables numéricas. Se guarda en caché para no recalcular en cada clic."""
    resultados = []
    for objetivo in numericas[:3]:
        predictores = [columna for columna in numericas if columna != objetivo]
        resultado = influencia.explicacion_conjunta(df, objetivo, predictores, categoricas)
        if resultado:
            resultados.append(resultado)
    return resultados


st.markdown(ESTILO_APP, unsafe_allow_html=True)
st.markdown(
    "<div class='hero'><h1>Análisis Inteligente de Datos</h1>"
    "<p>Carga tus archivos y obtén de forma automática estadísticas, correlaciones, valores atípicos, "
    "grupos, tendencias y un resumen con prioridades y recomendaciones.</p>"
    "<span class='etiqueta'>Análisis local</span>"
    "<span class='etiqueta'>Sin costo</span>"
    "<span class='etiqueta'>Los datos no salen de tu equipo</span></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Configuración")
    archivos = st.file_uploader("Archivos CSV o Excel", type=["csv", "xlsx"], accept_multiple_files=True)
    umbral_r = st.slider("Umbral de correlación fuerte", 0.5, 0.95, 0.7, 0.05)
    contaminacion = st.slider("Proporción esperada de atípicos", 0.01, 0.20, 0.05, 0.01)
    st.caption("El umbral define qué tan fuerte debe ser una correlación para reportarse. "
               "La proporción de atípicos aplica solo al método Isolation Forest.")

if not archivos:
    st.info("Sube uno o varios archivos en la barra lateral para comenzar.")
    st.stop()

datos, errores_lectura = leer_archivos(archivos)
for error in errores_lectura:
    st.warning(error)
if not datos:
    st.error("Ningún archivo pudo analizarse. Revisa el formato o el contenido.")
    st.stop()

resumen_archivos = pd.DataFrame(
    [{"conjunto": nombre_archivo, "filas": len(tabla), "columnas": tabla.shape[1]} for nombre_archivo, tabla in datos.items()]
)
with st.expander("Conjuntos cargados", expanded=len(datos) > 1):
    st.dataframe(resumen_archivos, hide_index=True)

nombre = st.selectbox("Conjunto a analizar", list(datos))
limpio, cambios_limpieza = limpiar(datos[nombre])
df, tipos = detectar_tipos(limpio)
numericas = columnas_de_tipo(tipos, "numérica")
categoricas = columnas_de_tipo(tipos, "categórica")
temporales = columnas_de_tipo(tipos, "temporal")
logicas = columnas_de_tipo(tipos, "lógica")
identificadores = columnas_de_tipo(tipos, "identificador")

with st.expander("Limpieza aplicada"):
    for cambio in cambios_limpieza:
        st.write(f"- {cambio}")

general = estadisticas.resumen_general(df)
if general["filas"] < 10:
    st.warning("Hay muy pocos registros. Los resultados estadísticos no son confiables con tan pocos datos.")
columnas_metricas = st.columns(4)
columnas_metricas[0].metric("Filas", f"{general['filas']:,}")
columnas_metricas[1].metric("Variables numéricas", len(numericas))
columnas_metricas[2].metric("Variables categóricas", len(categoricas))
columnas_metricas[3].metric("Valores vacíos", f"{general['valores_nulos']:,}")

st.markdown(
    "".join(f"<span class='chip'>{escape(tipo)}: {escape(columna)}</span>" for columna, tipo in tipos.items()),
    unsafe_allow_html=True,
)

# Cálculos compartidos por los hallazgos, las pestañas y el reporte.
matriz = correlacion.matriz_correlacion(df, numericas) if len(numericas) > 1 else pd.DataFrame()
pares = (
    correlacion.pares_fuertes(matriz, umbral_r)
    if not matriz.empty
    else pd.DataFrame(columns=["variable 1", "variable 2", "r"])
)
resumen_atipicos = atipicos.resumen_atipicos(df, numericas)
dependencias = dependencia.tabla_dependencias(df, categoricas, numericas)
tendencias = temporal.resumen_tendencias(df, temporales, numericas)
resumen_logicas = estadisticas.resumen_logicas(df, logicas)
influencias = calcular_influencias(df, numericas, categoricas + logicas) if len(numericas) >= 2 else []
tabla_influencia = pd.DataFrame(
    [
        {
            "variable objetivo": resultado["objetivo"],
            "explicado juntas (%)": resultado["r2"],
            "variables más influyentes": ", ".join(resultado["variables"]),
        }
        for resultado in influencias
    ],
    columns=["variable objetivo", "explicado juntas (%)", "variables más influyentes"],
)

# Agrupamiento de referencia para los hallazgos (con las primeras variables numéricas).
frase_grupos, silueta = None, None
variables_base = numericas[:4]
if len(variables_base) >= 2:
    matriz_base, indices_base = clustering.preparar_datos(df, variables_base)
    if len(indices_base) >= 10:
        puntajes_base = clustering.elegir_k(matriz_base)
        k_base = max(puntajes_base, key=puntajes_base.get)
        silueta = puntajes_base[k_base]
        frase_grupos = insights.frase_clusters(puntajes_base, k_base, variables_base)

nulos_pct = 100 * general["valores_nulos"] / max(general["filas"] * general["columnas"], 1)
hallazgos = ia.construir_hallazgos(
    nulos_pct,
    dependencias,
    pares,
    resumen_atipicos,
    tendencias,
    resumen_logicas,
    frase_grupos,
    silueta,
    influencias=[ia.hallazgo_influencia(resultado) for resultado in influencias],
)
conteo_tipos = pd.Series(list(tipos.values())).value_counts().to_dict()
resumen_md = ia.redactar_resumen(nombre, hallazgos, general["filas"], conteo_tipos)

seccion("Resumen")
with st.container(key="resumen"):
    st.markdown(resumen_md)

seccion("Hallazgos clave")
if hallazgos:
    for hallazgo in hallazgos:
        st.markdown(hallazgo_html(hallazgo), unsafe_allow_html=True)
else:
    st.info("No hay hallazgos destacados con los umbrales actuales.")

tab_resumen, tab_relaciones, tab_atipicos, tab_grupos, tab_tiempo, tab_reporte = st.tabs(
    ["Resumen de datos", "Relaciones", "Atípicos", "Agrupamiento", "Tiempo", "Reporte"]
)

with tab_resumen:
    st.markdown("#### Tipos de variables detectados")
    st.dataframe(pd.DataFrame(list(tipos.items()), columns=["variable", "tipo detectado"]), hide_index=True)
    if identificadores:
        st.caption(f"Excluidas del análisis por ser identificadores únicos: {', '.join(identificadores)}.")

    descriptivas = estadisticas.descriptivas_numericas(df, numericas)
    if not descriptivas.empty:
        st.markdown("#### Estadísticas descriptivas")
        st.dataframe(descriptivas.round(3))

    categorias = estadisticas.descriptivas_categoricas(df, categoricas)
    if not categorias.empty:
        st.markdown("#### Variables categóricas")
        st.dataframe(categorias, hide_index=True)

    if not resumen_logicas.empty:
        st.markdown("#### Variables lógicas (Sí/No)")
        st.dataframe(resumen_logicas, hide_index=True)

    if numericas:
        columna = st.selectbox("Distribución de", numericas, key="distribucion")
        izquierda, derecha = st.columns(2)
        izquierda.plotly_chart(graficos.histograma(df, columna))
        derecha.plotly_chart(graficos.diagrama_caja(df, columna))

    if categoricas:
        columna = st.selectbox("Frecuencia de", categoricas, key="frecuencia")
        st.plotly_chart(graficos.barras_categoria(df, columna))

with tab_relaciones:
    st.markdown("#### Qué explica cada categoría")
    if dependencias.empty:
        st.caption("Ninguna categoría explica al menos 10% de la variación de una variable numérica.")
    else:
        st.dataframe(dependencias, hide_index=True)

    st.markdown("#### Influencia combinada")
    if influencias:
        st.dataframe(tabla_influencia, hide_index=True)
    else:
        st.caption("No hay suficientes datos o variables que expliquen de forma conjunta una variable numérica.")

    if len(numericas) < 2:
        st.info("Se necesitan al menos dos variables numéricas para analizar correlaciones.")
    else:
        st.markdown("#### Correlaciones")
        metodo = st.radio("Método de correlación", ["pearson", "spearman"], horizontal=True)
        st.plotly_chart(graficos.mapa_calor(correlacion.matriz_correlacion(df, numericas, metodo)))

        izquierda, derecha = st.columns(2)
        eje_x = izquierda.selectbox("Eje X", numericas, index=0, key="eje_x")
        eje_y = derecha.selectbox("Eje Y", numericas, index=1, key="eje_y")
        color = st.selectbox("Colorear por (opcional)", [None, *categoricas], key="color_dispersion")
        st.plotly_chart(graficos.dispersion(df, eje_x, eje_y, color))

        if categoricas:
            grupo = st.selectbox("Comparar por categoría", categoricas, key="grupo_caja")
            numerica = st.selectbox("Variable numérica", numericas, key="numerica_caja")
            st.plotly_chart(graficos.diagrama_caja_por_grupo(df, numerica, grupo))

with tab_atipicos:
    if not numericas:
        st.info("No hay variables numéricas para detectar valores atípicos.")
    else:
        st.markdown("#### Porcentaje de atípicos por variable (IQR y Z-score)")
        st.dataframe(resumen_atipicos, hide_index=True)

        marcas = atipicos.atipicos_isolation_forest(df[numericas], contaminacion)
        porcentaje = 100 * marcas.mean()
        st.metric("Registros atípicos según Isolation Forest", f"{marcas.sum():,} ({porcentaje:.1f}%)")
        if marcas.any():
            st.markdown("#### Registros marcados como atípicos")
            st.dataframe(df.loc[marcas, numericas].head(100))

with tab_grupos:
    if len(numericas) < 2:
        st.info("Se necesitan al menos dos variables numéricas para agrupar los datos.")
    else:
        variables_grupo = st.multiselect("Variables para agrupar", numericas, default=variables_base)
        if len(variables_grupo) < 2:
            st.info("Elige al menos dos variables para agrupar.")
        else:
            matriz_escalada, indices = clustering.preparar_datos(df, variables_grupo)
            if len(indices) < 10:
                st.warning("Hay muy pocos registros completos para formar grupos confiables.")
            else:
                metodo_grupos = st.radio("Método de agrupamiento", ["K-means", "DBSCAN"], horizontal=True)
                if metodo_grupos == "K-means":
                    puntajes = clustering.elegir_k(matriz_escalada)
                    k_sugerido = max(puntajes, key=puntajes.get)
                    k = st.selectbox(
                        "Número de grupos (se sugiere el de mejor silueta)",
                        list(puntajes),
                        index=list(puntajes).index(k_sugerido),
                    )
                    etiquetas = clustering.agrupar(matriz_escalada, k)
                    frase_seleccion = insights.frase_clusters(puntajes, k, variables_grupo)
                else:
                    izquierda, derecha = st.columns(2)
                    eps = izquierda.slider("Distancia máxima entre vecinos (eps)", 0.1, 3.0, 0.5, 0.1)
                    minimo = derecha.slider("Mínimo de registros por grupo", 3, 30, 5)
                    etiquetas = clustering.agrupar_dbscan(matriz_escalada, eps, minimo)
                    frase_seleccion = insights.frase_dbscan(etiquetas, variables_grupo)

                coordenadas, varianza = clustering.proyectar_2d(matriz_escalada)
                st.info(frase_seleccion)
                st.caption(f"La proyección 2D conserva el {varianza:.0%} de la variación original.")
                st.plotly_chart(graficos.clusters_2d(coordenadas, etiquetas))

                st.markdown("#### Promedio de cada variable por grupo")
                perfil = df.loc[indices, variables_grupo].assign(grupo=etiquetas).groupby("grupo").mean().round(2)
                st.dataframe(perfil)

with tab_tiempo:
    if not temporales:
        st.info("No se detectaron columnas de fecha en este conjunto.")
    elif not numericas:
        st.info("No hay variables numéricas para seguir en el tiempo.")
    else:
        izquierda, derecha = st.columns(2)
        fecha = izquierda.selectbox("Columna de fecha", temporales, key="fecha_tiempo")
        variable = derecha.selectbox("Variable a seguir", numericas, key="variable_tiempo")
        serie = temporal.serie_mensual(df, fecha, variable)
        if len(serie) < temporal.MINIMO_PERIODOS:
            st.info("Hacen falta al menos 3 meses con datos para mostrar una tendencia.")
        else:
            st.plotly_chart(graficos.linea_temporal(serie, f"Promedio mensual de {variable}"))
        if not tendencias.empty:
            st.markdown("#### Cambio entre el primer y el último mes")
            st.dataframe(tendencias, hide_index=True)

with tab_reporte:
    st.markdown("Genera un reporte HTML con el resumen, los hallazgos y las tablas.")
    textos_hallazgos = [f"{hallazgo.texto} {hallazgo.recomendacion}" for hallazgo in hallazgos]
    secciones = [
        ("Resumen", f"<div style='white-space:pre-wrap'>{escape(resumen_md)}</div>"),
        ("Limpieza aplicada", reporte.lista_html(cambios_limpieza)),
        ("Hallazgos priorizados", reporte.lista_html(textos_hallazgos)),
        ("Tipos de variables", pd.DataFrame(list(tipos.items()), columns=["variable", "tipo"]).to_html(index=False)),
        ("Estadísticas descriptivas", descriptivas.round(3).to_html() if not descriptivas.empty else "<p>Sin variables numéricas.</p>"),
        ("Variables lógicas", tabla_o_mensaje(resumen_logicas, "Sin variables lógicas.")),
        ("Qué explica cada categoría", tabla_o_mensaje(dependencias, "Ninguna categoría explica al menos 10% de la variación.")),
        ("Influencia combinada", tabla_o_mensaje(tabla_influencia, "No hay suficientes datos para una explicación conjunta.")),
        ("Atípicos", tabla_o_mensaje(resumen_atipicos, "Sin variables numéricas.")),
        ("Tendencias en el tiempo", tabla_o_mensaje(tendencias, "Sin columnas de fecha con suficientes datos.")),
    ]
    if len(numericas) > 1:
        grafica = graficos.mapa_calor(matriz).to_html(full_html=False, include_plotlyjs="cdn")
        secciones.append(("Correlaciones", grafica + tabla_o_mensaje(pares, "Sin pares con correlación fuerte.")))

    html = reporte.generar_html(f"Reporte de análisis: {nombre}", secciones)
    st.download_button(
        "Descargar reporte HTML",
        data=html,
        file_name=f"reporte_{Path(nombre).stem}.html",
        mime="text/html",
    )
