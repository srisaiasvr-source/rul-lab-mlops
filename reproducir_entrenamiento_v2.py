
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE = Path(__file__).resolve().parent
SEED = 42
RUL_MAX = 125

# Archivos
TRAIN = BASE / "train_FD001.txt"
TEST = BASE / "test_FD001.txt"
RUL_TEST = BASE / "RUL_FD001.txt"
MODELOS = BASE / "modelos"

# Recuperar las mismas variables del modelo V1
features = list(joblib.load(MODELOS / "features_fd001_v1.pkl"))

columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def cargar_datos(ruta):
    return pd.read_csv(
        ruta,
        sep=r"\s+",
        header=None,
        names=columnas
    )

train = cargar_datos(TRAIN)
test = cargar_datos(TEST)

# RUL de entrenamiento
vida_maxima = train.groupby("unit")["cycle"].transform("max")

train["RUL"] = np.minimum(
    vida_maxima - train["cycle"],
    RUL_MAX
)

# Separación por motores: 80/20
rng = np.random.default_rng(SEED)
motores = rng.permutation(train["unit"].unique())

n_train = int(len(motores) * 0.8)

motores_train = motores[:n_train]
motores_val = motores[n_train:]

datos_train = train[
    train["unit"].isin(motores_train)
].copy()

datos_val = train[
    train["unit"].isin(motores_val)
].copy()

# Crear entrenamiento aumentado con perturbaciones
# Solo se utilizan motores de entrenamiento.
aumentados = [datos_train.copy()]

for sensor, intensidad in [
    ("sensor_9", 1.0),
    ("sensor_11", -1.0)
]:
    copia = datos_train.copy()

    desviacion = datos_train[sensor].std()

    copia[sensor] += intensidad * desviacion

    aumentados.append(copia)

train_v2 = pd.concat(
    aumentados,
    ignore_index=True
)

# Modelo candidato V2
modelo_v2 = RandomForestRegressor(
    n_estimators=200,
    random_state=SEED,
    n_jobs=-1,
    min_samples_leaf=2
)

print("Entrenando modelo V2...")

modelo_v2.fit(
    train_v2[features],
    train_v2["RUL"]
)

# Evaluación en motores de validación no utilizados
# para entrenar.
pred_val = modelo_v2.predict(datos_val[features])

rmse = np.sqrt(
    mean_squared_error(datos_val["RUL"], pred_val)
)

mae = mean_absolute_error(
    datos_val["RUL"],
    pred_val
)

r2 = r2_score(
    datos_val["RUL"],
    pred_val
)

print("\nRESULTADOS V2 - VALIDACION")
print(f"Motores entrenamiento: {len(motores_train)}")
print(f"Motores validación: {len(motores_val)}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2: {r2:.4f}")

# Guardar como candidato, sin reemplazar V1
joblib.dump(
    modelo_v2,
    MODELOS / "modelo_rul_fd001_v2_reproducido.pkl"
)

joblib.dump(
    features,
    MODELOS / "features_fd001_v2_reproducido.pkl"
)

print("\nModelo V2 guardado correctamente.")

# Guardar métricas del entrenamiento V2
import json
from datetime import datetime

metricas_v2 = {
    "fecha_entrenamiento": datetime.now().isoformat(),
    "modelo": "RandomForestRegressor",
    "version": "V2",
    "dataset": "NASA C-MAPSS FD001",
    "motores_entrenamiento": len(motores_train),
    "motores_validacion": len(motores_val),
    "rmse_validacion": float(rmse),
    "mae_validacion": float(mae),
    "r2_validacion": float(r2)
}

ruta_metricas = BASE / "metricas_entrenamiento_v2.json"

with open(ruta_metricas, "w", encoding="utf-8") as f:
    json.dump(metricas_v2, f, indent=4)

print("Metricas V2 guardadas correctamente.")
