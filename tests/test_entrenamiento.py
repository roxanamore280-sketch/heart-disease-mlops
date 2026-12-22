"""Comprobaciones automáticas de los datos y del entrenamiento.

Ejecución, desde la raíz del proyecto:

    uv run pytest tests/test_entrenamiento.py -v
"""

import joblib
import numpy as np
import pytest

from mlops_course.config import load_config, resolve_path
from mlops_course.data import comprobar_hash, load_data, split_data, x_y

CFG = load_config()
RUTA_DATOS = resolve_path(CFG["datos"]["ruta"])
RUTA_METADATOS = resolve_path(CFG["datos"]["metadatos"])


def particion():
    """Carga los datos y los divide igual que en train.py."""
    df = load_data(RUTA_DATOS)
    return split_data(
        df,
        test_size=CFG["datos"]["test_size"],
        val_size=CFG["datos"]["val_size"],
        semilla=CFG["semilla"],
    )


def test_hash_de_los_datos():
    """El CSV es la copia común: su huella coincide con la de los metadatos."""
    hash_datos = comprobar_hash(RUTA_DATOS, RUTA_METADATOS)
    assert hash_datos.startswith("6d2db9bc")


def test_sin_duplicados_y_particion_correcta():
    """No hay pacientes repetidos y train, validación y test no comparten filas."""
    df = load_data(RUTA_DATOS)
    assert df.duplicated().sum() == 0

    train, val, test = particion()
    assert len(train) == 193
    assert len(val) == 49
    assert len(test) == 61
    assert set(train.index) & set(test.index) == set()
    assert set(val.index) & set(test.index) == set()


def test_datos_de_inferencia_con_target_se_rechazan():
    """Si un CSV de inferencia trae la columna target, se rechaza."""
    with pytest.raises(ValueError):
        load_data(RUTA_DATOS, es_entrenamiento=False)


def test_modelo_guardado_se_carga_y_predice():
    """El modelo guardado se carga con joblib y da probabilidades entre 0 y 1."""
    ruta_modelo = resolve_path(CFG["artefactos"]["modelo"])
    if not ruta_modelo.exists():
        pytest.skip("No hay modelo guardado: ejecuta antes mlops_course.train")

    modelo = joblib.load(ruta_modelo)
    _, val, _ = particion()
    X_val, _ = x_y(val)
    probabilidades = modelo.predict_proba(X_val)[:, 1]

    assert len(probabilidades) == len(X_val)
    assert np.all((probabilidades >= 0) & (probabilidades <= 1))
