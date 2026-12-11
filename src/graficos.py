"""Gráficos interactivos con Plotly, con un estilo visual coherente."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Paleta sobria, en línea con el tema de la app.
COLORES = ["#4338CA", "#0E7490", "#B45309", "#047857", "#B91C1C", "#7C3AED", "#CA8A04"]
PLANTILLA = "plotly_white"


def _estilizar(fig: go.Figure, titulo: str) -> go.Figure:
    """Aplica el estilo común a todas las gráficas."""
    fig.update_layout(
        template=PLANTILLA,
        title=dict(text=titulo, x=0.02, font=dict(size=18, color="#1F1537")),
        colorway=COLORES,
        font=dict(family="Segoe UI, sans-serif", color="#1F1537"),
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def histograma(df: pd.DataFrame, columna: str) -> go.Figure:
    """Distribución de una variable numérica."""
    fig = px.histogram(df, x=columna, nbins=30, color_discrete_sequence=[COLORES[0]])
    return _estilizar(fig, f"Distribución de {columna}")


def diagrama_caja(df: pd.DataFrame, columna: str) -> go.Figure:
    """Diagrama de caja para ver mediana, cuartiles y atípicos."""
    fig = px.box(df, y=columna, points="outliers", color_discrete_sequence=[COLORES[1]])
    return _estilizar(fig, f"Diagrama de caja: {columna}")


def diagrama_caja_por_grupo(df: pd.DataFrame, numerica: str, categorica: str) -> go.Figure:
    """Compara la distribución de una variable numérica entre categorías."""
    fig = px.box(df, x=categorica, y=numerica, color=categorica)
    return _estilizar(fig, f"{numerica} por {categorica}")


def dispersion(df: pd.DataFrame, x: str, y: str, color: str | None = None) -> go.Figure:
    """Diagrama de dispersión entre dos variables numéricas."""
    fig = px.scatter(df, x=x, y=y, color=color, opacity=0.75)
    return _estilizar(fig, f"{x} frente a {y}")


def mapa_calor(matriz: pd.DataFrame, titulo: str = "Matriz de correlación") -> go.Figure:
    """Mapa de calor de la matriz de correlación."""
    fig = px.imshow(
        matriz,
        zmin=-1,
        zmax=1,
        color_continuous_scale=["#B91C1C", "#FFFFFF", "#4338CA"],
        text_auto=".2f",
        aspect="auto",
    )
    return _estilizar(fig, titulo)


def barras_categoria(df: pd.DataFrame, columna: str) -> go.Figure:
    """Frecuencia de las categorías de una variable."""
    conteo = df[columna].value_counts().reset_index()
    conteo.columns = [columna, "frecuencia"]
    fig = px.bar(conteo.head(20), x=columna, y="frecuencia", color_discrete_sequence=[COLORES[2]])
    return _estilizar(fig, f"Frecuencia de {columna}")


def linea_temporal(serie: pd.Series, titulo: str) -> go.Figure:
    """Tendencia de una variable a lo largo del tiempo."""
    datos = serie.rename("valor").reset_index()
    datos.columns = ["mes", "valor"]
    fig = px.line(datos, x="mes", y="valor", markers=True, color_discrete_sequence=[COLORES[0]])
    return _estilizar(fig, titulo)


def clusters_2d(coordenadas, etiquetas, titulo: str = "Grupos encontrados (PCA 2D)") -> go.Figure:
    """Grupos proyectados en dos dimensiones."""
    datos = pd.DataFrame(
        {"Componente 1": coordenadas[:, 0], "Componente 2": coordenadas[:, 1], "Grupo": etiquetas.astype(str)}
    )
    fig = px.scatter(datos, x="Componente 1", y="Componente 2", color="Grupo", opacity=0.8)
    return _estilizar(fig, titulo)
