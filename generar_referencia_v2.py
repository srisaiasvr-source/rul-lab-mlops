
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SEED = 42

columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train = pd.read_csv(
    BASE / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columnas
)

features = list(joblib.load(
    BASE / "modelos/features_fd001_v2.pkl"
))

rng = np.random.default_rng(SEED)
motores = rng.permutation(train["unit"].unique())

n_train = int(len(motores) * 0.8)
motores_train = motores[:n_train]
motores_val = motores[n_train:]

datos_train = train[
    train["unit"].isin(motores_train)
].copy()

referencia = datos_train[features].copy()

salida = BASE / "X_train_reference_v2.csv"
referencia.to_csv(salida, index=False)

evidencia = {
    "dataset": "NASA C-MAPSS FD001",
    "modelo": "V2",
    "seed": SEED,
    "motores_entrenamiento": len(motores_train),
    "motores_validacion": len(motores_val),
    "filas_referencia": len(referencia),
    "variables": features,
    "origen": "80 motores de entrenamiento V2",
    "archivo": salida.name
}

with open(
    BASE / "evidencia_referencia_v2.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(evidencia, f, indent=4)

print("\n=== REFERENCIA V2 ===")
print("Motores entrenamiento:", len(motores_train))
print("Motores validacion:", len(motores_val))
print("Filas referencia:", len(referencia))
print("Variables:", len(features))
print("Archivo:", salida.name)
