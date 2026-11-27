"""
services.py - Lógica de negocio: algoritmos de IA reutilizables.

Este módulo no conoce FastAPI ni Pydantic: recibe tipos nativos de Python y
devuelve diccionarios, de modo que se puede probar de forma independiente.
"""
import random
import string
from typing import Dict, List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier


# ==========================================================================
# 1. ALGORITMO GENÉTICO - reconstrucción de un mensaje oculto
# ==========================================================================
def ejecutar_genetico(
    mensaje: str,
    tam_poblacion: int,
    max_generaciones: int,
    prob_cruce: float,
    prob_mutacion: float,
) -> Dict:
    """
    Cromosoma = cadena de la misma longitud que el mensaje.
    Aptitud   = número de caracteres que coinciden en su posición (máx = len(mensaje)).
    Selección por torneo, cruce de un punto, mutación por gen y elitismo (1 individuo).
    """
    rng = random.Random()
    longitud = len(mensaje)
    # Alfabeto: ASCII imprimible + cualquier carácter extra que traiga el mensaje (acentos, ñ...)
    genes = list(dict.fromkeys(string.printable[:95] + mensaje))

    def aptitud(ind: List[str]) -> int:
        return sum(1 for a, b in zip(ind, mensaje) if a == b)

    def torneo(poblacion, fits, k=3) -> List[str]:
        idx = rng.sample(range(len(poblacion)), min(k, len(poblacion)))
        return poblacion[max(idx, key=lambda i: fits[i])]

    def cruzar(p1, p2):
        if longitud > 1 and rng.random() < prob_cruce:
            punto = rng.randint(1, longitud - 1)
            return p1[:punto] + p2[punto:], p2[:punto] + p1[punto:]
        return p1[:], p2[:]

    def mutar(ind):
        return [rng.choice(genes) if rng.random() < prob_mutacion else g for g in ind]

    poblacion = [[rng.choice(genes) for _ in range(longitud)] for _ in range(tam_poblacion)]
    historial: List[int] = []
    mejor: List[str] = poblacion[0]
    mejor_fit = -1
    generaciones = 0

    for generaciones in range(1, max_generaciones + 1):
        fits = [aptitud(ind) for ind in poblacion]
        idx_mejor = max(range(len(poblacion)), key=lambda i: fits[i])
        if fits[idx_mejor] >= mejor_fit:
            mejor_fit, mejor = fits[idx_mejor], poblacion[idx_mejor][:]
        historial.append(mejor_fit)

        if mejor_fit == longitud:  # convergencia: mensaje reconstruido
            break

        nueva = [mejor[:]]  # elitismo
        while len(nueva) < tam_poblacion:
            h1, h2 = cruzar(torneo(poblacion, fits), torneo(poblacion, fits))
            nueva.append(mutar(h1))
            if len(nueva) < tam_poblacion:
                nueva.append(mutar(h2))
        poblacion = nueva

    return {
        "estado": "exitoso",
        "mensaje_oculto_objetivo": mensaje,
        "solucion_obtenida": "".join(mejor),
        "aptitud_alcanzada": mejor_fit,
        "generaciones_ejecutadas": generaciones,
        "convergencia": mejor_fit == longitud,
        "historial_fitness_max": historial,
    }


# ==========================================================================
# 2. ÁRBOL DE DECISIÓN - riesgo de afección cardiaca
# ==========================================================================
_FEATURES = ["edad", "presion_sistolica", "colesterol", "frecuencia_max", "angina_ejercicio"]


def _generar_dataset(n: int = 1500, semilla: int = 42):
    """
    Dataset sintético y reproducible para entrenar el árbol al iniciar la API.
    >>> Si en el curso usaron un CSV real (p. ej. UCI Heart Disease), reemplacen
    >>> esta función para cargarlo con pandas/numpy y conservar las mismas 5 columnas.
    """
    rng = np.random.default_rng(semilla)
    edad = rng.integers(18, 101, n)
    presion = rng.integers(80, 221, n)
    colesterol = rng.integers(100, 501, n)
    fc_max = rng.integers(60, 221, n)
    angina = rng.integers(0, 2, n)

    puntaje = (
        0.05 * (edad - 50)
        + 0.02 * (presion - 130)
        + 0.012 * (colesterol - 220)
        - 0.03 * (fc_max - 140)
        + 1.6 * angina
        + rng.normal(0, 0.7, n)
    )
    y = (puntaje > 0.5).astype(int)
    X = np.column_stack([edad, presion, colesterol, fc_max, angina])
    return X, y


def _entrenar_arbol() -> DecisionTreeClassifier:
    X, y = _generar_dataset()
    modelo = DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=42)
    modelo.fit(X, y)
    return modelo


# Se entrena una sola vez al importar el módulo (no en cada petición)
_ARBOL = _entrenar_arbol()


def predecir_riesgo(paciente: Dict[str, int]) -> Dict:
    x = np.array([[paciente[c] for c in _FEATURES]])
    clase = int(_ARBOL.predict(x)[0])
    prob = float(_ARBOL.predict_proba(x)[0][list(_ARBOL.classes_).index(1)])

    if prob < 0.33:
        nivel = "Bajo"
    elif prob < 0.66:
        nivel = "Medio"
    else:
        nivel = "Alto"

    return {
        "estado": "exitoso",
        "paciente_evaluado": paciente,
        "clase_predicha": clase,
        "diagnostico_texto": (
            "Riesgo de Afección Cardiaca Detectado" if clase == 1 else "Sin Riesgo de Afección Cardiaca"
        ),
        "probabilidad_riesgo": round(prob, 2),
        "nivel_riesgo": nivel,
    }


# ==========================================================================
# 3. K-MEANS - segmentación no supervisada
# ==========================================================================
def ejecutar_kmeans(k: int, max_iter: int, datos: List[List[float]]) -> Dict:
    X = np.asarray(datos, dtype=float)
    modelo = KMeans(n_clusters=k, max_iter=max_iter, n_init=10, random_state=42)
    etiquetas = modelo.fit_predict(X)

    return {
        "estado": "exitoso",
        "k_utilizado": k,
        "num_muestras": int(X.shape[0]),
        "centroides_finales": np.round(modelo.cluster_centers_, 2).tolist(),
        "etiquetas_asignadas": [int(e) for e in etiquetas],
        "inercia_wcss": round(float(modelo.inertia_), 2),
    }
