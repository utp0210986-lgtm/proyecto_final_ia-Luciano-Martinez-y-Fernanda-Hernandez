"""
main.py - PUNTO DE ACCESO ÚNICO.

Inicializa FastAPI y declara los tres endpoints POST. No contiene lógica de
algoritmos (vive en services.py) ni esquemas de validación (viven en models.py).

Ejecución:  uvicorn main:app --reload --port 8000
Swagger UI: http://localhost:8000/docs
"""
from fastapi import FastAPI

import services
from models import (
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse,
    GeneticoRequest,
    GeneticoResponse,
)

app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description="Algoritmo Genético, Árbol de Decisión y K-Means expuestos como endpoints POST.",
    version="1.0.0",
)


@app.post("/genetico", response_model=GeneticoResponse, tags=["Algoritmo Genético"])
def genetico(req: GeneticoRequest):
    """Reconstruye un mensaje oculto mediante un ciclo evolutivo."""
    return services.ejecutar_genetico(
        mensaje=req.mensaje_oculto,
        tam_poblacion=req.tam_poblacion,
        max_generaciones=req.max_generaciones,
        prob_cruce=req.prob_cruce,
        prob_mutacion=req.prob_mutacion,
    )


@app.post("/arbol_decision", response_model=ArbolDecisionResponse, tags=["ML Supervisado"])
def arbol_decision(req: ArbolDecisionRequest):
    """Predice presencia/ausencia de riesgo cardiaco con un Árbol de Decisión."""
    return services.predecir_riesgo(req.model_dump())


@app.post("/cluster", response_model=ClusterResponse, tags=["ML No Supervisado"])
def cluster(req: ClusterRequest):
    """Agrupa una matriz de puntos en K clusters (K-Means) y calcula la inercia WCSS."""
    return services.ejecutar_kmeans(req.k_clusters, req.max_iteraciones, req.datos)
