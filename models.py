"""
models.py - Esquemas de validación Pydantic (Request / Response).

Todos los modelos de entrada y salida de la API viven en este único archivo.
Si un payload no cumple las restricciones, FastAPI responde automáticamente
con HTTP 422 (Unprocessable Entity) y el detalle de cada campo inválido.
"""
import math
from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# --------------------------------------------------------------------------
# 1. Algoritmo Genético
# --------------------------------------------------------------------------
class GeneticoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mensaje_oculto: str = Field(
        ..., min_length=1, max_length=200,
        description="Mensaje objetivo que el algoritmo debe reconstruir.",
        examples=["IA EVOLUTIVA 2026"],
    )
    tam_poblacion: int = Field(..., gt=10, le=500, description="Individuos por generación.", examples=[200])
    max_generaciones: int = Field(..., gt=1, le=1000, description="Límite de generaciones.", examples=[300])
    prob_cruce: float = Field(..., ge=0.0, le=1.0, description="Probabilidad de cruce.", examples=[0.8])
    prob_mutacion: float = Field(..., ge=0.0, le=0.5, description="Probabilidad de mutación por gen.", examples=[0.05])


class GeneticoResponse(BaseModel):
    estado: str
    mensaje_oculto_objetivo: str
    solucion_obtenida: str
    aptitud_alcanzada: int
    generaciones_ejecutadas: int
    convergencia: bool
    historial_fitness_max: List[int]


# --------------------------------------------------------------------------
# 2. Árbol de decisión (ML supervisado)
# --------------------------------------------------------------------------
class ArbolDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edad: int = Field(..., ge=18, le=100, examples=[55])
    presion_sistolica: int = Field(..., ge=80, le=220, examples=[145])
    colesterol: int = Field(..., ge=100, le=500, examples=[240])
    frecuencia_max: int = Field(..., ge=60, le=220, examples=[130])
    angina_ejercicio: int = Field(..., ge=0, le=1, description="0 = no, 1 = sí.", examples=[1])


class PacienteEvaluado(BaseModel):
    edad: int
    presion_sistolica: int
    colesterol: int
    frecuencia_max: int
    angina_ejercicio: int


class ArbolDecisionResponse(BaseModel):
    estado: str
    paciente_evaluado: PacienteEvaluado
    clase_predicha: int
    diagnostico_texto: str
    probabilidad_riesgo: float
    nivel_riesgo: str


# --------------------------------------------------------------------------
# 3. Clustering K-Means (ML no supervisado)
# --------------------------------------------------------------------------
class ClusterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k_clusters: int = Field(..., ge=2, le=10, examples=[3])
    max_iteraciones: int = Field(..., gt=5, le=500, examples=[100])
    datos: List[List[float]] = Field(
        ..., min_length=2,
        description="Matriz de puntos sin etiquetar (n_muestras x n_dimensiones).",
        examples=[[[25, 60], [80, 15], [55, 49], [27, 62], [78, 17], [53, 50]]],
    )

    @field_validator("datos")
    @classmethod
    def validar_matriz(cls, datos: List[List[float]]) -> List[List[float]]:
        dimension = len(datos[0])
        if dimension == 0:
            raise ValueError("Los puntos deben tener al menos una dimensión.")
        for i, fila in enumerate(datos):
            if len(fila) != dimension:
                raise ValueError(
                    f"La fila {i} tiene {len(fila)} valores, se esperaban {dimension} (todas las filas deben medir lo mismo)."
                )
            if not all(math.isfinite(v) for v in fila):
                raise ValueError(f"La fila {i} contiene valores no finitos (NaN o infinito).")
        return datos

    @model_validator(mode="after")
    def validar_k_vs_muestras(self):
        if self.k_clusters > len(self.datos):
            raise ValueError(
                f"k_clusters ({self.k_clusters}) no puede ser mayor que el número de muestras ({len(self.datos)})."
            )
        return self


class ClusterResponse(BaseModel):
    estado: str
    k_utilizado: int
    num_muestras: int
    centroides_finales: List[List[float]]
    etiquetas_asignadas: List[int]
    inercia_wcss: float
