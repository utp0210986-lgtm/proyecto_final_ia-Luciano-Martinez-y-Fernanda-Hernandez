# API RESTful de Inteligencia Artificial con FastAPI

Backend en Python que expone tres endpoints `POST` independientes, cada uno basado en un algoritmo visto en el curso de **Fundamentos de Inteligencia Artificial**:

| Endpoint | Algoritmo | Tipo |
|---|---|---|
| `POST /genetico` | Algoritmo Genético (reconstrucción de un mensaje oculto) | Metaheurística |
| `POST /arbol_decision` | Árbol de Decisión (riesgo de afección cardiaca) | ML supervisado |
| `POST /cluster` | K-Means (segmentación y métrica WCSS) | ML no supervisado |

## Integrantes
- _Luciano Raziel Martinez Mendoza _
- _Maria Fernanda Henandez Juarez_


## Arquitectura

```
proyecto_final_ia/
├── main.py          # Punto de acceso único: FastAPI + declaración de los 3 endpoints
├── models.py        # Esquemas Pydantic (Request / Response) con Field, ge, le, gt
├── services.py      # Lógica de negocio: AG, Árbol de Decisión y K-Means
├── requirements.txt
└── README.md
```

- **main.py** solo declara rutas y delega en `services.py`. No existen `routers/`.
- **models.py** concentra toda la validación. Un payload inválido devuelve **HTTP 422** con el detalle del campo.
- **services.py** no depende de FastAPI; se puede probar de forma aislada.
- Todas las respuestas son JSON.

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone <URL_DEL_REPOSITORIO>
cd proyecto_final_ia

python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate

pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn main:app --reload --port 8000
```

Swagger UI (para la demostración): <http://localhost:8000/docs>

## Endpoints

### 1. `POST /genetico`

| Campo | Tipo | Restricción |
|---|---|---|
| `mensaje_oculto` | str | 1 a 200 caracteres |
| `tam_poblacion` | int | 10 < x ≤ 500 |
| `max_generaciones` | int | 1 < x ≤ 1000 |
| `prob_cruce` | float | 0.0 ≤ x ≤ 1.0 |
| `prob_mutacion` | float | 0.0 ≤ x ≤ 0.5 |

```bash
curl -X POST http://localhost:8000/genetico \
  -H "Content-Type: application/json" \
  -d '{"mensaje_oculto":"IA EVOLUTIVA 2026","tam_poblacion":200,"max_generaciones":300,"prob_cruce":0.8,"prob_mutacion":0.05}'
```

Respuesta (ejemplo):

```json
{
  "estado": "exitoso",
  "mensaje_oculto_objetivo": "IA EVOLUTIVA 2026",
  "solucion_obtenida": "IA EVOLUTIVA 2026",
  "aptitud_alcanzada": 17,
  "generaciones_ejecutadas": 36,
  "convergencia": true,
  "historial_fitness_max": [3, 4, 6, 8, 10, 12, 14, 15, 17]
}
```

**Cómo funciona:** cromosoma = cadena del mismo largo que el mensaje; aptitud = caracteres correctos en su posición; selección por torneo, cruce de un punto, mutación por gen y elitismo. Se detiene al reconstruir el mensaje o al llegar a `max_generaciones`.

### 2. `POST /arbol_decision`

| Campo | Tipo | Restricción |
|---|---|---|
| `edad` | int | 18 – 100 |
| `presion_sistolica` | int | 80 – 220 |
| `colesterol` | int | 100 – 500 |
| `frecuencia_max` | int | 60 – 220 |
| `angina_ejercicio` | int | 0 o 1 |

```bash
curl -X POST http://localhost:8000/arbol_decision \
  -H "Content-Type: application/json" \
  -d '{"edad":55,"presion_sistolica":145,"colesterol":240,"frecuencia_max":130,"angina_ejercicio":1}'
```

Respuesta (ejemplo):

```json
{
  "estado": "exitoso",
  "paciente_evaluado": {"edad": 55, "presion_sistolica": 145, "colesterol": 240, "frecuencia_max": 130, "angina_ejercicio": 1},
  "clase_predicha": 1,
  "diagnostico_texto": "Riesgo de Afección Cardiaca Detectado",
  "probabilidad_riesgo": 0.65,
  "nivel_riesgo": "Medio"
}
```

`nivel_riesgo`: **Bajo** (< 0.33), **Medio** (0.33 – 0.66), **Alto** (≥ 0.66). El árbol (`DecisionTreeClassifier`, profundidad 5) se entrena una sola vez al arrancar la API.

> **Nota sobre los datos:** el modelo se entrena con un dataset sintético reproducible (`_generar_dataset` en `services.py`). Con un dataset real, basta reemplazar esa función.

### 3. `POST /cluster`

| Campo | Tipo | Restricción |
|---|---|---|
| `k_clusters` | int | 2 – 10 (y ≤ número de muestras) |
| `max_iteraciones` | int | 5 < x ≤ 500 |
| `datos` | List[List[float]] | mínimo 2 filas, todas con la misma dimensión (cualquier número de columnas) |

```bash
curl -X POST http://localhost:8000/cluster \
  -H "Content-Type: application/json" \
  -d '{"k_clusters":3,"max_iteraciones":100,"datos":[[25,60],[80,15],[55,49],[27,62],[78,17],[53,50]]}'
```

Respuesta (ejemplo):

```json
{
  "estado": "exitoso",
  "k_utilizado": 3,
  "num_muestras": 6,
  "centroides_finales": [[54.0, 49.5], [79.0, 16.0], [26.0, 61.0]],
  "etiquetas_asignadas": [2, 1, 0, 2, 1, 0],
  "inercia_wcss": 10.5
}
```

## Validación (HTTP 422)

```bash
curl -X POST http://localhost:8000/arbol_decision \
  -H "Content-Type: application/json" \
  -d '{"edad":10,"presion_sistolica":145,"colesterol":240,"frecuencia_max":130,"angina_ejercicio":3}'
```

Devuelve `422 Unprocessable Entity` indicando que `edad` debe ser ≥ 18 y `angina_ejercicio` ≤ 1.
