
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"

# Cargar ambos modelos
original = joblib.load(
    MODELOS / "modelo_rul_fd001_v2.pkl"
)

reproducido = joblib.load(
    MODELOS / "modelo_rul_fd001_v2_reproducido.pkl"
)

# Cargar características
features = list(joblib.load(
    MODELOS / "features_fd001_v2.pkl"
))

features_repro = list(joblib.load(
    MODELOS / "features_fd001_v2_reproducido.pkl"
))

if features != features_repro:
    raise ValueError("Las variables no coinciden")

# Cargar datos de prueba
columnas = (
    ["engine_id", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test = pd.read_csv(
    BASE / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columnas
)

X = test[features]

# Comparar predicciones
pred_original = original.predict(X)
pred_repro = reproducido.predict(X)

diferencia = np.abs(pred_original - pred_repro)

print("\nRESULTADOS DE REPRODUCIBILIDAD V2")
print("Predicciones:", len(pred_original))
print("Diferencia máxima:", diferencia.max())
print("Diferencia media:", diferencia.mean())

coinciden = np.allclose(
    pred_original,
    pred_repro,
    rtol=1e-10,
    atol=1e-10
)

print("Predicciones equivalentes:", coinciden)

if coinciden:
    print("VALIDACIÓN SUPERADA")
else:
    print("VALIDACIÓN NO SUPERADA")

import json
from datetime import datetime

evidencia = {
    "proyecto": "RUL Lab - MLOps",
    "dataset": "NASA C-MAPSS FD001",
    "fecha_validacion": datetime.now().isoformat(),
    "modelo": "RandomForestRegressor V2",
    "tipo_validacion": "Reproduccion del entrenamiento",
    "predicciones_comparadas": int(len(pred_original)),
    "diferencia_maxima": float(diferencia.max()),
    "diferencia_media": float(diferencia.mean()),
    "tolerancia_absoluta": 1e-10,
    "tolerancia_relativa": 1e-10,
    "predicciones_equivalentes": bool(coinciden),
    "resultado": "SUPERADA" if coinciden else "NO SUPERADA",
    "observacion": (
        "Consistencia numerica del entrenamiento "
        "en el entorno local actual. "
        "No constituye validacion externa."
    )
}

ruta = BASE / "evidencia_reproducibilidad_v2.json"

with open(ruta, "w", encoding="utf-8") as archivo:
    json.dump(
        evidencia,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print(f"\nEvidencia guardada: {ruta}")
