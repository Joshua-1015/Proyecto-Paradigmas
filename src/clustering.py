"""Agrupamiento (clustering) con K-means y DBSCAN, y visualización con PCA."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def preparar_datos(df: pd.DataFrame, columnas: list[str]) -> tuple[np.ndarray, pd.Index]:
    """Elimina filas con nulos y escala las variables a media 0 y desviación 1.

    Returns:
        La matriz escalada y los índices de las filas usadas.
    """
    validas = df[columnas].dropna()
    escaladas = StandardScaler().fit_transform(validas)
    return escaladas, validas.index


def elegir_k(matriz: np.ndarray, rango: range = range(2, 7)) -> dict[int, float]:
    """Calcula el coeficiente de silueta para cada número de grupos con K-means."""
    puntajes = {}
    for k in rango:
        if k >= len(matriz):
            break
        etiquetas = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(matriz)
        puntajes[k] = round(silhouette_score(matriz, etiquetas), 3)
    return puntajes


def agrupar(matriz: np.ndarray, k: int) -> np.ndarray:
    """Asigna cada fila a uno de k grupos con K-means."""
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(matriz)


def agrupar_dbscan(matriz: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> np.ndarray:
    """Agrupa por densidad con DBSCAN. La etiqueta -1 marca los registros que no pertenecen a ningún grupo."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(matriz)


def proyectar_2d(matriz: np.ndarray) -> tuple[np.ndarray, float]:
    """Reduce la matriz a 2 dimensiones con PCA.

    Returns:
        Las coordenadas 2D y la proporción de varianza que conservan.
    """
    pca = PCA(n_components=2, random_state=42)
    coordenadas = pca.fit_transform(matriz)
    return coordenadas, float(pca.explained_variance_ratio_.sum())
