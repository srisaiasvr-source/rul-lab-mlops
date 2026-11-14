
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

mlflow.set_tracking_uri("http://127.0.0.1:5000")

nombre = "RUL_FD001_RandomForest"
uri = f"models:/{nombre}/1"

print("Cargando modelo desde MLflow Registry...")
modelo_registry = mlflow.sklearn.load_model(uri)

print("Cargando modelo local V2...")
modelo_local = joblib.load(
    BASE / "modelos" / "modelo_rul_fd001_v2.pkl"
)

features = joblib.load(
    BASE / "modelos" / "features_fd001_v2.pkl"
)

print("Cargando datos de referencia...")
datos = pd.read_csv(BASE / "X_train_reference.csv")

X = datos[features].head(100)

pred_registry = modelo_registry.predict(X)
pred_local = modelo_local.predict(X)

diferencia = np.max(
    np.abs(pred_registry - pred_local)
)

equivalentes = np.allclose(
    pred_registry,
    pred_local,
    rtol=1e-10,
    atol=1e-10
)

print("\nRESULTADOS REGISTRY")
print("Predicciones:", len(X))
print("Diferencia máxima:", diferencia)
print("Predicciones equivalentes:", equivalentes)

if not equivalentes:
    raise RuntimeError(
        "Las predicciones no coinciden"
    )

print("VALIDACIÓN REGISTRY SUPERADA")
