"""Funciones de datos y evaluación para la demo local C-MAPSS FD001."""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import ks_2samp, wasserstein_distance

COLUMNS = (["engine_id", "cycle"] + [f"op_setting_{i}" for i in range(1, 4)]
           + [f"sensor_{i}" for i in range(1, 22)])
MODEL_FILES = ("modelo_rul_fd001_v1.pkl", "features_fd001_v1.pkl")


def load_cmapps(uploaded) -> pd.DataFrame:
    """Carga un archivo C-MAPSS .txt de 26 columnas o CSV con cabeceras."""
    name = getattr(uploaded, "name", "datos.txt").lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded)
        if not set(COLUMNS).issubset(df.columns):
            raise ValueError("El CSV debe contener engine_id, cycle, op_setting_1..3 y sensor_1..21.")
    else:
        df = pd.read_csv(uploaded, sep=r"\s+", header=None)
        if df.shape[1] != 26:
            raise ValueError(f"Se esperaban 26 columnas C-MAPSS y se encontraron {df.shape[1]}.")
        df.columns = COLUMNS
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df.empty or df[COLUMNS].isna().any().any():
        raise ValueError("El archivo está vacío o contiene valores ausentes en columnas obligatorias.")
    if not df["engine_id"].gt(0).all() or not df["cycle"].gt(0).all():
        raise ValueError("engine_id y cycle deben ser positivos.")
    if df.duplicated(subset=["engine_id", "cycle"]).any():
        raise ValueError("Hay ciclos repetidos para un mismo motor.")
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def load_features(obj) -> list[str]:
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if not isinstance(obj, (list, tuple)) or not all(isinstance(x, str) for x in obj):
        raise ValueError("features_fd001_v1.pkl debe contener una lista de nombres de variables.")
    features = list(obj)
    if len(features) != len(set(features)) or not features:
        raise ValueError("La lista de variables está vacía o contiene duplicados.")
    if any(x in ("RUL", "RUL_raw", "max_cycle", "engine_id", "cycle") for x in features):
        raise ValueError("La lista de variables incluye columnas objetivo o identificadores.")
    return features


def predict_df(model, features: list[str], df: pd.DataFrame) -> pd.DataFrame:
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Faltan variables requeridas por el modelo: {missing}.")
    x = df[features]
    predictions = np.asarray(model.predict(x), dtype=float).reshape(-1)
    if len(predictions) != len(df) or not np.isfinite(predictions).all():
        raise ValueError("El modelo produjo predicciones inválidas.")
    out = df.copy()
    out["RUL_predicho"] = np.maximum(predictions, 0)
    return out


def attach_official_rul(df: pd.DataFrame, rul_file, clip: int = 125) -> pd.DataFrame:
    """Convierte RUL al fin de cada trayectoria test a RUL por ciclo para gráficos.

    En la prueba oficial NASA la métrica principal usa solo la última fila de cada motor.
    Se reporta RUL recortado a 125 para compararlo con entrenamiento recortado.
    """
    y = pd.read_csv(rul_file, sep=r"\s+", header=None).iloc[:, 0]
    ids = sorted(df["engine_id"].unique())
    if len(y) != len(ids):
        raise ValueError(f"RUL.txt contiene {len(y)} motores y test contiene {len(ids)}; no coinciden.")
    if (y < 0).any() or y.isna().any():
        raise ValueError("El archivo de RUL tiene datos inválidos.")
    last_rul = pd.Series(np.asarray(y, dtype=float), index=ids)
    max_cycle = df.groupby("engine_id")["cycle"].max()
    out = df.copy()
    out["RUL_real_sin_recorte"] = (
        out["engine_id"].map(last_rul) + out["engine_id"].map(max_cycle) - out["cycle"]
    )
    out["RUL_real"] = out["RUL_real_sin_recorte"].clip(upper=clip)
    return out


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df.groupby("engine_id")["cycle"].idxmax()].sort_values("engine_id").reset_index(drop=True)


def metrics(y_true, y_pred) -> dict[str, float]:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp))}


def nasa_score(y_true, y_pred) -> float:
    """NASA PHM08 score: penaliza más el pronóstico tardío (RUL sobreestimado)."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1,
                                 np.exp(d / 10) - 1)))


def shifted_sensor(df: pd.DataFrame, sensor: str, shift_std: float, ref: pd.DataFrame):
    """Perturbación artificial de sensor, sin modificar la etiqueta verdadera."""
    if sensor not in df or sensor not in ref:
        raise ValueError("Sensor ausente en el dataset de referencia o de prueba.")
    delta = float(ref[sensor].std()) * float(shift_std)
    out = df.copy()
    out[sensor] = out[sensor].astype(float) + delta
    return out, delta


def drift_stats(a, b) -> dict[str, float]:
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    ks = ks_2samp(a, b)
    return {"KS": float(ks.statistic), "p_valor_KS": float(ks.pvalue),
            "Wasserstein": float(wasserstein_distance(a, b))}
