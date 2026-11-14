
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"
SEED = 42
RUL_MAX = 125

# Cargar dataset de entrenamiento
ruta = BASE / "train_FD001.txt"

columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train = pd.read_csv(
    ruta,
    sep=r"\s+",
    header=None,
    names=columnas
)

# Calcular RUL real
vida_maxima = train.groupby("unit")["cycle"].transform("max")
train["RUL"] = np.minimum(
    vida_maxima - train["cycle"],
    RUL_MAX
)

# Reproducir división 80/20
rng = np.random.default_rng(SEED)
motores = rng.permutation(train["unit"].unique())

n_train = int(len(motores) * 0.8)
motores_val = motores[n_train:]

datos_val = train[
    train["unit"].isin(motores_val)
].copy()

modelos = {
    "V1": (
        "modelo_rul_fd001_v1.pkl",
        "features_fd001_v1.pkl"
    ),
    "V2": (
        "modelo_rul_fd001_v2.pkl",
        "features_fd001_v2.pkl"
    ),
    "V2_reproducido": (
        "modelo_rul_fd001_v2_reproducido.pkl",
        "features_fd001_v2_reproducido.pkl"
    )
}

resultados = []

for nombre, (archivo_modelo, archivo_features) in modelos.items():

    modelo = joblib.load(MODELOS / archivo_modelo)
    features = list(joblib.load(MODELOS / archivo_features))

    pred = modelo.predict(datos_val[features])

    resultados.append({
        "modelo": nombre,
        "motores_validacion": len(motores_val),
        "rmse": float(np.sqrt(mean_squared_error(
            datos_val["RUL"], pred
        ))),
        "mae": float(mean_absolute_error(
            datos_val["RUL"], pred
        )),
        "r2": float(r2_score(
            datos_val["RUL"], pred
        ))
    })

df = pd.DataFrame(resultados)

print("\n=== COMPARACION DE MODELOS ===")
print(df.to_string(index=False))

salida = BASE / "comparacion_modelos_validacion.json"

with open(salida, "w", encoding="utf-8") as f:
    json.dump(resultados, f, indent=4)

print("\nComparacion guardada correctamente.")
