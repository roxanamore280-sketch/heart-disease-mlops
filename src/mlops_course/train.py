"""Entrenamiento del modelo de enfermedad cardiaca (Heart Diusease)

Uso (desde la raíz del proyecto):

    uv run python -m mlops_course.train               # baseline
    uv run python -m mlops_course.train --busqueda    # sesión 2: GridSearchCV acotado
    APP_ENV=preprod uv run python -m mlops_course.train
"""

import argparse
import json
import subprocess
from datetime import datetime
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from mlops_course.config import PROJECT_ROOT, load_config, resolve_path, tracking_uri
from mlops_course.data import comprobar_hash, load_data, split_data, x_y
from mlops_course.models import build_pipeline


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, umbral: float) -> dict:
    """Métricas de clasificación con el umbral de decisión configurado."""
    # Calcular la probabilidad de la clase 1 con predict_proba, aplicar el
    # umbral y devolver un dict con roc_auc, f1, precision, recall y accuracy.
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    dict_metricas = {
        "roc_auc": roc_auc_score(y, y_prob),
        "f1": f1_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "accuracy": accuracy_score(y, y_pred),
        "falsos_negativos": int(fn),
        "falsos_positivos": int(fp),
    }

    return dict_metricas


def commit_actual() -> str:
    """Devuelve el commit de Git del código, o 'desconocido' si no se puede leer."""
    try:
        salida = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        )
        return salida.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def save_artifacts(model: Pipeline, metadatos: dict[str, Any], cfg: dict) -> None:
    """Guarda el pipeline (joblib) y sus metadatos (JSON) en `artifacts/`."""
    # Crear la carpeta si no existe, guardar el modelo con joblib.dump en
    # cfg["artefactos"]["modelo"] y los metadatos con json.dump en
    # cfg["artefactos"]["metadatos"]. Usa resolve_path para las rutas.
    # Serializamos nuestro modelo
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filename=ruta_modelo)

    # Guardamos nuestros metadatos
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])

    with ruta_metadatos.open("w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {ruta_modelo} y metadatos en {ruta_metadatos}")


def registrar_experimento(metadatos: dict[str, Any], cfg: dict) -> None:
    """Añade una fila con este entrenamiento al registro de experimentos (CSV)."""
    # Datos que identifican el entrenamiento
    fila = {
        "fecha": metadatos["entrenado_en"],
        "run_name": metadatos["run_name"],
        "tipo": metadatos["tipo"],
        "parametros": json.dumps(metadatos["parametros"]),
        "mlflow_run_id": metadatos["mlflow_run_id"],
        "model_version": metadatos["model_version"],
        "commit": metadatos["commit"],
        "version_datos": metadatos["datos"]["version"],
    }
    # Se añaden todas las métricas (val_..., test_... y cv_mejor_score si existe)
    fila.update(metadatos["metricas"])

    ruta = resolve_path(cfg["artefactos"]["experimentos"])
    ruta.parent.mkdir(parents=True, exist_ok=True)

    nueva_fila = pd.DataFrame([fila])
    if ruta.exists():
        registro = pd.read_csv(ruta)
        registro = pd.concat([registro, nueva_fila], ignore_index=True)
    else:
        registro = nueva_fila
    registro.to_csv(ruta, index=False)

    print(f"Experimento añadido al registro: {ruta}")


def guardar_graficos(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    umbral: float,
    cfg: dict,
    nombre: str,
) -> list:
    """Guarda la matriz de confusión y la curva ROC (conjunto de test) como PNG."""
    carpeta = resolve_path(cfg["artefactos"]["figuras"])
    carpeta.mkdir(parents=True, exist_ok=True)

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= umbral).astype(int)

    # 1. Matriz de confusión
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred, display_labels=["Sano", "Enfermo"], cmap="Blues"
    )
    plt.title(f"Matriz de confusión - {nombre} (test)")
    plt.xlabel("Predicción del modelo")
    plt.ylabel("Valor real")
    ruta_matriz = carpeta / f"matriz_confusion_{nombre}.png"
    plt.savefig(ruta_matriz, bbox_inches="tight")
    plt.close()

    # 2. Curva ROC
    RocCurveDisplay.from_predictions(y, y_prob, name=nombre)
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Azar (AUC = 0.5)")
    plt.title(f"Curva ROC - {nombre} (test)")
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos (recall)")
    plt.legend()
    ruta_roc = carpeta / f"curva_roc_{nombre}.png"
    plt.savefig(ruta_roc, bbox_inches="tight")
    plt.close()

    print(f"Gráficos guardados en {carpeta}")
    return [ruta_matriz, ruta_roc]


def search(cfg: dict, train: pd.DataFrame) -> tuple[Pipeline, dict, float]:
    """Búsqueda acotada de hiperparámetros con validación cruzada SOLO sobre train."""
    # TODO S2: crear un GridSearchCV con build_pipeline(...), param_grid,
    # cv=StratifiedKFold(..., shuffle=True, random_state=semilla) y scoring
    # tomados de cfg["busqueda"]. Ajustarlo SOLO con train y devolver
    # (best_estimator_, best_params_, best_score_).

    # Obtenemos las variables independientes y el target del conjunto de datos
    # de entrenamiento
    X_train, y_train = x_y(train)

    # Cargamos la configuración de búsqueda de hiperparámetros
    busqueda = cfg["busqueda"]

    # Creamos el pipeline
    modelo = build_pipeline(cfg["modelo"]["tipo"], cfg["modelo"]["parametros"])

    # Creamos nuestro grid search
    grid_search = GridSearchCV(
        estimator=modelo,
        param_grid=busqueda["param_grid"],
        scoring=busqueda["scoring"],
        # cv=busqueda["cv"],
        cv=StratifiedKFold(
            n_splits=busqueda["cv"], shuffle=True, random_state=cfg["semilla"]
        ),
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)

    # Mostramos los resultados y los devolvemos
    print(f"Mejor resultado de {busqueda['scoring']}: {grid_search.best_score_:.4f}")
    print(f"Mejores hiperparámetros: {grid_search.best_params_}")

    return (
        grid_search.best_estimator_,
        grid_search.best_params_,
        grid_search.best_score_,
    )


def log_to_mlflow(
    cfg: dict,
    model: Pipeline,
    params: dict,
    metricas: dict[str, float],
    X_ejemplo: pd.DataFrame,
    run_name: str,
    figuras: list,
) -> tuple[str, str]:
    """Registra parámetros, métricas y modelo. Devuelve (run_id, versión registrada)."""
    # TODO S2: set_tracking_uri(tracking_uri(cfg)), set_experiment, y dentro de
    # mlflow.start_run(run_name=...): log_params, log_param("umbral", ...),
    # log_metrics, log_dict(cfg, "config.yaml") y mlflow.sklearn.log_model(...,
    # name="model", input_example=X_ejemplo, registered_model_name=...,
    # serialization_format="cloudpickle"). Devolver (run_id, versión registrada).

    # Indicamos cuál es la BBDD a utilizar de MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # Seteamos el experimento (proyecto o caso de uso; por ejemplo, iris o churn)
    # sobre el que vamos a trabajar
    mlflow.set_experiment(cfg["mlflow"]["experimento"])

    # Hacemos log del modelo que acabamos de entrenar
    with mlflow.start_run(run_name=run_name) as run:
        # Hiperparámetros y otros valores de configuración
        mlflow.log_params(params)
        mlflow.log_param("umbral", cfg["modelo"]["umbral"])

        # Guardamos las métricas
        mlflow.log_metrics(metricas)

        # Guardamos nuestro fichero de configuración
        mlflow.log_dict(cfg, "config.yaml")

        # Guardamos el modelo entrenado en MLflow
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_ejemplo,
            registered_model_name=cfg["mlflow"]["modelo_registrado"],
            serialization_format="cloudpickle",
        )

        # Guardamos la estructura del dataset (aparecerá en el apartado Dataset)
        dataset = mlflow.data.from_pandas(X_ejemplo)
        mlflow.log_input(dataset)

        # Guardamos una foto de los datos tanto en Parquet como CSV
        # Se verán en "Artifacts"
        mlflow.log_table(X_ejemplo, "datasets/muestra_heart.parquet")
        mlflow.log_artifact(str(resolve_path(cfg["datos"]["ruta"])), "datasets")

        # Ver en formato CSV
        # mlflow.log_input()
        # Etiquetamos la ejecución
        mlflow.set_tags({"entorno": cfg["entorno"], "tipo": cfg["modelo"]["tipo"]})
        # Guardamos los gráficos (matriz de consusión y curva ROC)
        for ruta in figuras:
            mlflow.log_artifact(str(ruta), "figuras")

    # Obtenemos el run_id y la versión registrada
    run_id = run.info.run_id
    version = model_info.registered_model_version

    return run_id, version


def main() -> None:

    # Generamos los diferentes argumentos que recibirá nuestro script

    parser = argparse.ArgumentParser(description="Entrena el modelo de Heart Disease")
    parser.add_argument("--entorno", default=None, help="dev | preprod (o APP_ENV)")
    parser.add_argument("--tipo", default=None, help="Modelo a entrenar")
    parser.add_argument("--busqueda", action="store_true", help="GridSearchCV acotado")
    args = parser.parse_args()

    # Cargar la configuración
    cfg = load_config(args.entorno)

    # Si se indica --tipo, se usa ese modelo con su parámetros del YAML
    if args.tipo:
        cfg["modelo"]["tipo"] = args.tipo
        cfg["modelo"]["parametros"] = cfg["parametros_por_modelo"][args.tipo]

    # Cargar los datos y dividir en train, validación y test
    ruta_datos = resolve_path(cfg["datos"]["ruta"])
    ruta_meta_datos = resolve_path(cfg["datos"]["metadatos"])
    hash_datos = comprobar_hash(ruta_datos, ruta_meta_datos)
    with ruta_meta_datos.open(encoding="utf-8") as f:
        version_datos = json.load(f)["version"]

    df = load_data(ruta_datos, es_entrenamiento=True)
    train, val, test = split_data(
        df,
        test_size=cfg["datos"]["test_size"],
        val_size=cfg["datos"]["val_size"],
        semilla=cfg["semilla"],
    )
    print(f"Filas -> train: {len(train)}, validación: {len(val)}, test: {len(test)}")
    X_train, y_train = x_y(train)
    umbral = cfg["modelo"]["umbral"]

    if args.busqueda:
        model, params, cv_score = search(cfg, train)
        run_name = "busqueda-grid"
    else:
        model = build_pipeline(cfg["modelo"]["tipo"], cfg["modelo"]["parametros"])
        model.fit(X_train, y_train)
        params = cfg["modelo"]["parametros"]
        run_name = cfg["modelo"]["tipo"]
        cv_score = None

    metricas = {f"val_{k}": v for k, v in evaluate(model, *x_y(val), umbral).items()}
    # El test se mira una vez, con el modelo ya elegido; no se usa para seleccionar.
    metricas |= {f"test_{k}": v for k, v in evaluate(model, *x_y(test), umbral).items()}
    if cv_score is not None:
        metricas["cv_mejor_score"] = cv_score
    for nombre, valor in metricas.items():
        print(f"  {nombre}: {valor:.4f}")

    X_test, y_test = x_y(test)
    figuras = guardar_graficos(model, X_test, y_test, umbral, cfg, run_name)

    run_id, version = log_to_mlflow(
        cfg,
        model,
        params,
        metricas,
        X_train.head(5),
        run_name,
        figuras,
    )

    metadatos = {
        "model_version": version,
        "mlflow_run_id": run_id,
        "run_name": run_name,
        "tipo": cfg["modelo"]["tipo"],
        "parametros": params,
        "umbral": umbral,
        "entorno": cfg["entorno"],
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "commit": commit_actual(),
        "datos": {
            "ruta": cfg["datos"]["ruta"],
            "version": version_datos,
            "sha256": hash_datos,
        },
        "metricas": metricas,
    }

    save_artifacts(model, metadatos, cfg)
    registrar_experimento(metadatos, cfg)

    # TODO S2: recargar el artefacto con joblib.load y comprobar con np.allclose
    # que predict_proba sobre validación coincide con el modelo en memoria.

    # Recuperamos el modelo de aquellos que he registrado
    modelo_recuperado = mlflow.sklearn.load_model(
        f"models:/{cfg['mlflow']['modelo_registrado']}/{version}"
    )

    # Comprobamos que si hacemos predict_proba sobre la validación,
    # obtenemos los mismos resultados que con el modelo en memoria
    X_val, _ = x_y(val)
    assert np.allclose(
        modelo_recuperado.predict_proba(X_val), model.predict_proba(X_val)
    )

    print(f"Modelo del run {run_id} recuperado y verificado.")


if __name__ == "__main__":
    main()
