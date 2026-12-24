# Heart Disease — proyecto MLOps

Proyecto final del módulo *Introducción al MLOps* (Máster en Data Science, PontIA).
Construye un flujo reproducible para **entrenar y guardar un pipeline, registrar
experimentos, predecir por lotes y por HTTP, y analizar el drift de los datos**.

> **Alcance.** Proyecto de máster con fines académicos. No es una herramienta de
> diagnóstico ni debe usarse para tomar decisiones clínicas. El tamaño y la
> antigüedad del dataset limitan las conclusiones.

## Autores y reparto de responsabilidades

| Integrante | Responsabilidades |
|---|---|
| **Roxana Moreno** | Datos y validación, pipeline de preprocesamiento, entrenamiento, experimentos (MLflow + CSV), métricas y gráficos, EDA, trazabilidad del artefacto |
| **Derlis Daniel** | Inferencia batch, API HTTP, contrato de entrada, registro de inferencias, análisis de drift con Evidently, comprobaciones automáticas de inferencia |
| **Ambos** | Prueba desde una copia limpia, demo, decisiones, limitaciones y siguiente paso |

Ambos integrantes conocen el conjunto de la solución. El historial de Git refleja
la contribución de cada uno.

## Flujo

```text
data/alt/heart_disease.csv (hash verificado)
        │
        ▼
 train ──▶ artifacts/model.joblib + metadata.json ──▶ MLflow (mlflow.db) + reports/experimentos.csv
        │
        ├──▶ predict (batch, CSV)  ┐
        ├──▶ api (POST /predict)   ├──▶ logs/inferencias.csv (sin datos clínicos)
        │                          ┘
        └──▶ monitoring (Evidently) ──▶ reports/drift_report.html
```

El mismo pipeline guardado (preprocesamiento + modelo) se usa en todas las vías
de predicción. Ninguna reentrena.

## Datos

| | |
|---|---|
| Dataset | UCI Heart Disease, subconjunto **Cleveland** (`processed.cleveland.data`) |
| Archivo | `data/alt/heart_disease.csv` (copia común **cleveland-binary-v1**, incluida en el repositorio) |
| SHA-256 | `6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58` (se comprueba al cargar) |
| Fuente | <https://archive.ics.uci.edu/dataset/45/heart+disease> · DOI <https://doi.org/10.24432/C52P4X> |
| Licencia | CC BY 4.0 · Janosi, Steinbrunn, Pfisterer y Detrano (1989) |
| Tamaño | 303 filas · 13 predictoras · 164 casos de clase 0 y 139 de clase 1 |
| Objetivo | `target`: 0 ausencia de enfermedad (`num = 0`), 1 presencia (`num > 0`) |
| Ausentes | 4 en `ca` y 2 en `thal` (se imputan dentro del pipeline, solo con entrenamiento) |

Diccionario completo de variables en [`data/alt/README.md`](data/alt/README.md).

**Partición** (semilla común 42, estratificada por `target`): 80 % entrenamiento
y 20 % test (242 / 61 filas). Del entrenamiento se reserva un 20 % para
validación (193 / 49 filas). El test solo se usa para la evaluación final.

**Duplicados.** El CSV no tiene filas repetidas (0 de 303), así que un mismo
paciente no puede quedar a la vez en entrenamiento y en test. Además,
`tests/test_entrenamiento.py` comprueba que las tres particiones no comparten
ninguna fila y que tienen 193 / 49 / 61 filas.

### EDA breve

Notebook: [`notebooks/eda_heart_disease.ipynb`](notebooks/eda_heart_disease.ipynb).

- **Columnas y tipos:** 13 predictoras (5 numéricas y 8 categóricas guardadas como números) y el `target`.
- **Ausentes y duplicados:** faltan 4 valores en `ca` y 2 en `thal` (menos del 2 %). Se imputan dentro del pipeline, solo con lo aprendido en entrenamiento. No hay filas duplicadas.
- **Balance de clases:** 54 % sanos y 46 % enfermos. Está bastante equilibrado, así que no se remuestrea, y la partición estratificada mantiene esa proporción.
- **Observaciones:**
  - Los enfermos tienen una frecuencia cardiaca máxima más baja (`thalach`, 139 frente a 158 de media) y más depresión del ST (`oldpeak`, 1,6 frente a 0,6).
  - El grupo asintomático (`cp = 4`) concentra la mayoría de los enfermos (73 %). Por eso `cp` se trata como categórica: sus códigos no tienen un orden.
  - `chol` tiene algún valor muy alto (máximo 564). Se mantiene porque es un valor posible.
  
## Estructura del repositorio

```text
.
├── configs/dev.yaml          # parámetros y rutas (sin rutas absolutas ni secretos)
├── data/
│   ├── alt/                  # dataset común + metadatos (hash) + diccionario
│   └── ejemplos/             # entradas de ejemplo: CSV válido/inválido y JSON para la API
├── notebooks/                # exploración (EDA)
├── src/mlops_course/
│   ├── data.py               # carga, validación del CSV y partición
│   ├── models.py             # pipeline: imputación + escalado + codificación + modelo
│   ├── train.py              # entrenamiento, MLflow, CSV de experimentos, gráficos, metadatos
│   ├── predict.py            # carga del artefacto, predicción batch, registro de inferencias
│   ├── schemas.py            # contrato de entrada/salida (Pydantic)
│   ├── api.py                # API FastAPI: /health y /predict
│   └── monitoring.py         # simulación del lote y drift con Evidently
├── scripts/                  # smoke test y generación de ejemplos
├── tests/                    # comprobaciones automáticas (pytest)
├── artifacts/                # pipeline guardado (model.joblib) + metadata.json
└── reports/                  # experimentos.csv, figuras, predicciones e informe de drift
```

## Preparar el entorno

Requisitos: **Python 3.12** (`.python-version`), [Git](https://git-scm.com/) y
[uv](https://docs.astral.sh/uv/). Las dependencias tienen versiones fijadas en
`pyproject.toml` y `uv.lock`.

```bash
git clone https://github.com/roxanamore280-sketch/heart-disease-mlops.git
cd heart-disease-mlops
uv sync
uv run python scripts/smoke_test.py --rapido
```

Instrucciones detalladas para macOS y Windows en [`SETUP.md`](SETUP.md).

> **Nota sobre Mac con procesador Intel.** `cryptography` (dependencia de
> MLflow) dejó de publicar binarios para macOS Intel a partir de la versión 49.
> Sin binario, `uv sync` intenta compilarla y falla si no hay OpenSSL instalado.
> Por eso se fija `cryptography<49` (la 48.0.1 tiene binario universal y MLflow
> la acepta): así el proyecto se instala igual en Mac Intel, Mac Apple Silicon,
> Windows y Linux.

## Comandos principales

| Paso | Comando |
|---|---|
| Entrenar el modelo final | `uv run python -m mlops_course.train` |
| Entrenar otro modelo | `uv run python -m mlops_course.train --tipo dummy` · `--tipo random_forest` |
| Búsqueda de hiperparámetros (validación cruzada en train) | `uv run python -m mlops_course.train --busqueda` |
| Ver los experimentos | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| Predicción batch | `uv run python -m mlops_course.predict` |
| API | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` |
| Drift | `uv run python -m mlops_course.monitoring simular` y después `... monitoring informe` |
| Tests | `uv run pytest -v` |

El repositorio incluye un pipeline ya entrenado (`artifacts/model.joblib`), así
que la inferencia y el drift funcionan sin entrenar antes. Si se borra, se
regenera con el primer comando.

## Entrenamiento y experimentos

**Modelos comparados.** Todos usan el mismo pipeline de `models.py` (imputación,
escalado y one-hot) y solo cambia el clasificador, que se elige con `--tipo`:

| Run | Modelo | Configuración |
|---|---|---|
| `dummy` | Línea base: `DummyClassifier` | `strategy = most_frequent` (siempre dice "sano") |
| `random_forest` | Random forest | 200 árboles, `random_state = 42` |
| `regresion_logistica` | Regresión logística | `C = 1.0`, `max_iter = 1000` |
| `busqueda-grid` | Regresión logística con `GridSearchCV` | `C` en {0.01, 0.1, 1, 10} × `class_weight` en {ninguno, balanced}; validación cruzada estratificada de 5 particiones, solo con train |

**Cómo se compara sin tocar test.** Los modelos se comparan con el conjunto de
validación (49 filas), y la búsqueda elige sus hiperparámetros con validación
cruzada dentro de train. Las métricas de test se guardan en cada run, pero no se
usan para elegir: solo sirven para confirmar el modelo elegido.

**Resultados en validación** (de `reports/experimentos.csv`; clase positiva = enfermedad):

| Run | ROC AUC | Recall | Precisión | F1 | Falsos negativos | Falsos positivos |
|---|---|---|---|---|---|---|
| `dummy` | 0,500 | 0,000 | 0,000 | 0,000 | 22 | 0 |
| `random_forest` | 0,911 | 0,773 | 0,773 | 0,773 | 5 | 5 |
| `regresion_logistica` | 0,948 | 0,773 | 0,895 | 0,829 | 5 | 2 |
| **`busqueda-grid`** | **0,944** | **0,818** | 0,818 | 0,818 | **4** | 4 |

En la validación cruzada, la búsqueda obtuvo un ROC AUC medio de 0,886.

**Métrica principal: ROC AUC.** Mide si el modelo da más probabilidad a los
enfermos que a los sanos, sin depender del umbral. Como criterio secundario se
miran el recall y los **falsos negativos**. Un falso negativo es un enfermo al
que el modelo da por sano, y es el error más grave. Un falso positivo supone
pruebas de más a una persona sana. Frente a la línea base: el Dummy no detecta a
ninguno de los 22 enfermos de validación (ROC AUC 0,5), y los tres modelos reales
lo superan con mucho.

**Modelo elegido: la regresión logística de la búsqueda** (`C = 0.1`,
`class_weight = balanced`, versión 4 en MLflow). Tiene prácticamente el mismo ROC
AUC que la regresión logística sin ajustar (0,944 frente a 0,948, una diferencia
muy pequeña con 49 filas) y es la que menos enfermos deja sin detectar (4 frente
a 5). A cambio, acepta 2 falsos positivos más. `class_weight = balanced` hace que
el modelo dé más peso a la clase enferma al entrenar. El random forest queda por
debajo en ROC AUC y comete más errores de los dos tipos.

**Umbral: 0,5** (`configs/dev.yaml`). No se ajusta, porque elegirlo con solo 49
filas de validación sería poco fiable, y el `class_weight` ya compensa hacia la
clase enferma.

**Confirmación en test** (61 filas, no usadas para elegir el modelo): ROC AUC 0,964, recall
0,929, 2 falsos negativos y 6 falsos positivos.

| Matriz de confusión (test) | Curva ROC (test) |
|---|---|
| ![Matriz de confusión](reports/figuras/matriz_confusion_busqueda-grid.png) | ![Curva ROC](reports/figuras/curva_roc_busqueda-grid.png) |

Las figuras de los otros modelos están en `reports/figuras/` y en cada run de
MLflow (carpeta `figuras`).

### Trazabilidad del artefacto

Cada entrenamiento escribe `artifacts/metadata.json`, que relaciona el artefacto
con su configuración, sus datos y el código:

| Campo | Ejemplo | Para qué |
|---|---|---|
| `model_version` | `4` | Versión en el registro de MLflow; la devuelven el batch y la API |
| `mlflow_run_id` | `896b4170…` | Ejecución de MLflow con parámetros, métricas y artefactos |
| `tipo`, `parametros`, `umbral` | `regresion_logistica`, `C=0.1`, `balanced`, `0.5` | Configuración usada |
| `commit` | `a993abc` | Versión del código que lo entrenó |
| `datos.version`, `datos.sha256` | `cleveland-binary-v1`, `6d2db9bc…` | Datos exactos usados |
| `metricas` | `val_*`, `test_*` | Resultados de esa ejecución |

Además, `reports/experimentos.csv` guarda una fila por entrenamiento con esos
mismos campos.

## Inferencia, API y monitorización

Todas las vías de predicción **reutilizan el mismo pipeline guardado**
(`artifacts/model.joblib`). Ninguna reentrena.

### Contrato de entrada

13 variables con los nombres del dataset. `target` **nunca** es una entrada.

| Tipo | Variable | Valores admitidos |
|---|---|---|
| Numérica | `age` | 1 – 120 |
| Numérica | `trestbps` | 50 – 250 |
| Numérica | `chol` | 50 – 700 |
| Numérica | `thalach` | 50 – 250 |
| Numérica | `oldpeak` | 0 – 10 |
| Categórica | `sex` | 0, 1 |
| Categórica | `cp` | 1, 2, 3, 4 |
| Categórica | `fbs` | 0, 1 |
| Categórica | `restecg` | 0, 1, 2 |
| Categórica | `exang` | 0, 1 |
| Categórica | `slope` | 1, 2, 3 |
| Categórica (opcional) | `ca` | 0, 1, 2, 3 o vacío |
| Categórica (opcional) | `thal` | 3, 6, 7 o vacío |

- Los rangos numéricos son límites de **plausibilidad** para detectar errores de
  captura o de unidades, no criterios clínicos. Se definen una sola vez en
  `schemas.py` y los usan la API y el batch.
- `ca` y `thal` pueden faltar, como en el dataset original: el pipeline los
  imputa con lo aprendido en entrenamiento.
- **Por qué se validan los valores:** el pipeline usa
  `OneHotEncoder(handle_unknown="ignore")`, así que un código desconocido
  (p. ej. `thal = 5`) no daría error, sino una predicción silenciosamente
  incorrecta. La validación lo impide.

### Inferencia batch

```bash
uv run python -m mlops_course.predict                                   # ejemplo válido
uv run python -m mlops_course.predict --input data/ejemplos/pacientes_invalidos.csv \
    --output reports/predicciones_invalidos.csv                         # ejemplo inválido
uv run python -m mlops_course.predict --input data/ejemplos/pacientes_sin_columna.csv
```

- Entrada por defecto: `data/ejemplos/pacientes_validos.csv`.
- Salida por defecto: `reports/predicciones.csv`.
- La salida conserva **todas las filas, en el mismo orden**, y añade
  `probabilidad` (de la clase 1), `prediccion` (0 sin enfermedad / 1 con
  enfermedad), `error`, `umbral` y `model_version`.

Los ejemplos se generan de forma reproducible con
`uv run python scripts/crear_ejemplos.py`. Las filas proceden del **conjunto de
test** (misma partición 80/20, semilla 42), no de entrenamiento.

**Dos niveles de error:**

| Tipo | Ejemplo | Comportamiento |
|---|---|---|
| Estructura | falta o sobra una columna, viene `target`, el archivo no existe | Se detiene con un mensaje claro (código de salida 1) |
| Fila | `thal = 5`, edad negativa, texto en un número, obligatorio vacío | Solo esa fila queda sin predicción, con el motivo en `error`; el resto se predice |

Resultado del ejemplo inválido:

```text
Modelo versión 4 | 5 filas leídas, 1 predichas, 4 con error
   probabilidad  prediccion                                          error
0           NaN        <NA>  thal no admitido (valores válidos: [3, 6, 7])
1           NaN        <NA>                    age fuera de rango [1, 120]
2           NaN        <NA>                           chol no es un número
3           NaN        <NA>                sex es obligatorio y está vacío
4        0.4398           0
```

Resultado del CSV sin columna:

```text
ERROR: Columnas incorrectas: faltan ['thal']. Se esperan exactamente estas 13: [...]
```

### API HTTP

```bash
uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000
```

Documentación interactiva: <http://127.0.0.1:8000/docs>. El modelo se carga
**una sola vez al arrancar**, no en cada petición.

| Endpoint | Respuesta |
|---|---|
| `GET /health` | `200 {"status": "ok", "model_version": "4"}` · `503` si no hay modelo |
| `POST /predict` | `200` con `prediccion`, `probabilidad`, `umbral`, `model_version` · `422` entrada inválida · `503` sin modelo |

#### Ejemplo válido

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/ejemplos/paciente_valido.json
```

```json
{"prediccion": 0, "probabilidad": 0.2915, "umbral": 0.5, "model_version": "4"}
```

Es el mismo paciente que la fila 0 de `pacientes_validos.csv`: el batch da
**la misma probabilidad (0.2915)**, lo que confirma que ambas vías usan el mismo
pipeline.

#### Ejemplo inválido

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/ejemplos/paciente_invalido.json
```

```json
{
  "detail": "La entrada no cumple el contrato de la API",
  "errores": [
    {"campo": "age",    "valor_recibido": -3,   "problema": "fuera de rango: debe ser >= 1"},
    {"campo": "sex",    "valor_recibido": null, "problema": "campo obligatorio ausente"},
    {"campo": "thal",   "valor_recibido": 5,    "problema": "valor no admitido; valores válidos: 3, 6, 7"},
    {"campo": "target", "valor_recibido": 1,    "problema": "'target' no puede enviarse: es lo que el modelo predice"}
  ]
}
```

El 422 por defecto de FastAPI es técnico y en inglés. Se sustituye por un
formato que indica **qué campo falla y por qué**, y se documenta en `/docs`.

Si falta el artefacto, la API arranca igualmente y responde `503` con el
comando para generarlo, en lugar de caerse sin explicación.

### Registro de inferencias

Cada ejecución del batch y cada petición a `/predict` añade una fila a
`logs/inferencias.csv`:

```text
fecha,origen,model_version,n_registros,n_predichos,n_errores,tipo_error,campos_con_error
2026-12-23T18:36:23+00:00,batch,4,5,5,0,,
2026-12-23T18:36:36+00:00,batch,4,5,1,4,validacion_fila,age;chol;sex;thal
2026-11-24T16:32:26+00:00,batch,,0,0,1,estructura,
2026-12-23T18:44:53+00:00,api,4,1,0,1,validacion,age;sex;target;thal
```

- **No se guarda ningún valor clínico**: solo *qué campos* fallaron, nunca su
  valor.
- Fecha en UTC, para no depender de la zona horaria del servidor.
- Se registran también los fallos (validación, estructura, `sin_modelo`): un
  registro solo de éxitos no sirve para monitorizar.
- Si no se puede escribir el registro, se avisa, pero **la predicción no
  falla**.

### Monitorización y drift

```bash
uv run python -m mlops_course.monitoring simular --escenario estable   # control
uv run python -m mlops_course.monitoring informe
uv run python -m mlops_course.monitoring simular                       # cambio controlado
uv run python -m mlops_course.monitoring informe
```

Salidas: `reports/drift_report.html` (informe interactivo de Evidently) y
`reports/drift_resumen.md` (tabla por variable).

#### Diseño

- **Referencia:** las 193 filas de **entrenamiento** (lo que el modelo conoce).
- **Lote actual:** una **copia** de las 61 filas de **test** (datos
  reservados), **sin `target`**, como llegarían los pacientes en producción.
  El CSV original y el test de evaluación no se modifican.
- **Cambio controlado** (escenario `cambio`): **edad +10 años** y **colesterol
  ×1,15**, que simula una población de más edad y con colesterol más alto (por
  ejemplo, otro centro). Los valores se mantienen dentro del contrato de
  entrada.
- **Escenario de control** (`estable`): la misma copia **sin cambios**. Sirve
  para distinguir las alertas causadas por el cambio de las que aparecen sin
  él.
- No se remuestrea el lote para inflar su tamaño: repetir 61 filas no aporta
  información y haría que los tests parecieran más concluyentes de lo que son.
- Se vigilan las 13 variables **y la probabilidad predicha**.

#### Método y criterio

Evidently `DataDriftPreset`, con sus valores por defecto para muestras pequeñas:

- Numéricas: test de **Kolmogórov-Smirnov**. Drift si **p-valor < 0,05**.
- Categóricas: **chi-cuadrado** (Z-test si son binarias). Drift si
  **p-valor < 0,05**.
- Conjunto: drift si al menos el **50 %** de las columnas lo presentan.

#### Resultados

| Columna | Control (sin cambio) | Con cambio | Medias ref. → actual (cambio) |
|---|---|---|---|
| `age` | no (p = 0,73) | **sí** (p < 0,001) | 54,5 → 64,0 |
| `chol` | no (p = 0,054) | **sí** (p = 0,025) | 248,2 → 269,3 |
| `restecg` | **sí** (p < 0,001) | **sí** (p < 0,001) | — |
| `ca` | **sí** (p = 0,022) | **sí** (p = 0,022) | — |
| `probabilidad` | no | no (p = 0,49) | 0,461 → 0,529 |
| Resto (9 columnas) | no | no | — |
| **Columnas con drift** | 2 de 14 | 4 de 14 (28,6 %) | drift del conjunto: **no** |

#### Interpretación

- **El cambio se detecta.** Las únicas alertas **nuevas** respecto al control
  son `age` y `chol`, justo las variables modificadas.
- **`restecg` y `ca` son falsas alarmas**, porque aparecen también sin ningún
  cambio:
  - `restecg = 1` aparece **1 vez** en entrenamiento y **3 veces** en el lote.
    Con categorías tan poco frecuentes, el chi-cuadrado no es fiable.
  - `ca` difiere por variación natural entre dos muestras pequeñas (por
    ejemplo, 3 vacíos en el lote frente a 1 en entrenamiento).
  - Además, con 14 tests a un nivel de 0,05 es esperable alguna alerta por
    azar.
  - Sin el escenario de control, estas alertas se habrían atribuido
    erróneamente al cambio introducido.
- **`chol` se detecta por muy poco** (p = 0,025; en el control ya estaba en
  0,054). Con 61 filas, los tests tienen poca potencia: un cambio de un 15 %
  apenas se distingue de la variación natural.
- **La salida del modelo se desplaza** (probabilidad media de 0,46 a 0,53),
  aunque sin superar el umbral de drift: el modelo tiende a asignar más riesgo
  a esta población.
- **Drift no es pérdida de rendimiento.** El lote no tiene etiquetas, así que
  **no se puede medir** si el modelo acierta más o menos. Un cambio en las
  entradas puede no afectar al rendimiento, o afectarlo mucho; sin etiquetas
  no se sabe.

#### Actuación propuesta

1. **No reentrenar automáticamente.** Una alerta de drift no lo justifica: sin
   etiquetas no hay evidencia de que el modelo haya empeorado.
2. **Investigar el origen:** ¿hay una población nueva (otro centro, otro
   programa de cribado) o un error en los datos (unidades, captura)? Los
   valores siguen dentro del contrato, así que no parece un error de formato.
3. **Conseguir etiquetas** de una muestra del lote para **medir el rendimiento
   real** (recall, precisión) en la nueva población.
4. **Reentrenar solo si esa evaluación muestra degradación**, incluyendo datos
   de la nueva población y comparando el candidato con el modelo actual sobre
   los mismos datos.
5. **Mejorar el método:** agrupar categorías raras (como `restecg = 1`) o
   exigir un tamaño mínimo por categoría antes del chi-cuadrado, y acumular
   lotes más grandes antes de concluir.

#### Limitaciones

- Muestras muy pequeñas (193 frente a 61): poca potencia y falsas alarmas en
  categorías poco frecuentes.
- Muchos tests a la vez sin corrección por comparaciones múltiples.
- El cambio es simulado; en un caso real la causa sería desconocida.

### Comprobaciones automáticas

```bash
uv run pytest -v
```

22 tests: 4 de datos y entrenamiento (`tests/test_entrenamiento.py)`y 18 de inferencia (`tests/test_api.py`). Los de inferencia son
**independientes de haber entrenado antes**: un *fixture* entrena un
pipeline con el mismo `build_pipeline` del proyecto, lo guarda con joblib en una
carpeta temporal y apunta la configuración allí. Así se prueba la **carga real
desde disco** sin tocar `artifacts/` ni `logs/`, y funcionan desde una copia
limpia del repositorio.

| Grupo | Qué comprueba |
|---|---|
| Carga del pipeline | Se carga desde disco y predice; si falta, el error explica cómo generarlo |
| API válida | `/health` 200 con versión; `/predict` 200 con clase, probabilidad y versión; acepta `ca`/`thal` vacíos |
| API inválida | 422 que señala el campo correcto: código no admitido, fuera de rango, texto, `target`, campo desconocido y obligatorio ausente |
| Sin modelo | `/health` y `/predict` responden 503 |
| Batch | Conserva filas y orden; marca filas inválidas sin detener el resto; rechaza columnas incorrectas |
| Coherencia | Batch y API dan la misma probabilidad para el mismo paciente |
| Registro | Columnas previstas y ninguna columna clínica |
| Contrato | `schemas.py` y `data.py` admiten los mismos códigos |
| Datos y entrenamiento | Hash del CSV, sin duplicados, partición 193 / 49 / 61 sin filas compartidas, rechazo de `target` en inferencia y carga del modelo guardado (`tests/test_entrenamiento.py`) |

## Decisiones principales, limitación y siguiente paso

> ✏️ **PENDIENTE — [Juntos] Revisar y completar con la parte de entrenamiento. Propuesta:**

**Decisiones principales**

- Un único pipeline (preprocesamiento + modelo) guardado con joblib y reutilizado
  en entrenamiento, batch y API: evita diferencias entre lo que se entrena y lo
  que se sirve.
- Contrato de entrada explícito: se validan nombres, tipos, rangos y códigos
  antes de predecir. Sin esta validación, un código desconocido daría una
  predicción incorrecta sin ningún aviso.
- Métrica principal ROC AUC (separa enfermos y sanos sin depender del umbral) y,
  como desempate, el número de falsos negativos, porque dejar sin detectar a un
  enfermo es el error más grave. Con ese criterio se elige la regresión logística
  de la búsqueda (`C = 0.1`, `class_weight = balanced`).

**Limitación relevante**

- Muestra pequeña y antigua (303 pacientes de un único hospital): los resultados
  no son generalizables, el test tiene solo 61 filas y el drift tiene poca
  potencia estadística y falsas alarmas en categorías poco frecuentes.
- `model_version` es el número del registro **local** de MLflow: si otra persona
  reentrena en su máquina, su numeración empieza en 1. Por eso los metadatos
  guardan también el `mlflow_run_id`, el commit y el hash de los datos.

**Siguiente paso priorizado**

- Conseguir etiquetas de una muestra de los nuevos datos para **medir el
  rendimiento real** cuando se detecte drift, antes de decidir si reentrenar.

## Demo

**Vídeo de la demo:** <https://drive.google.com/file/d/1uJfOvR_Tfmwz4CZYh4ncXUuOonsvmlGc/view?usp=sharing>

La demo sigue los comandos de este README: artefacto cargable, predicción batch,
petición HTTP e informe de drift.
