
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"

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

for version in ["v1", "v2"]:
    print(f"\nVerificando modelo {version.upper()}")

    ruta_modelo = MODELOS / f"modelo_rul_fd001_{version}.pkl"
    ruta_features = MODELOS / f"features_fd001_{version}.pkl"

    modelo = joblib.load(ruta_modelo)
    features = list(joblib.load(ruta_features))

    X = test[features].copy()

    prediccion_1 = modelo.predict(X)

    modelo_recargado = joblib.load(ruta_modelo)
    prediccion_2 = modelo_recargado.predict(X)

    iguales = np.allclose(
    prediccion_1,
    prediccion_2,
    rtol=1e-10,
    atol=1e-10
    )

    print(f"Variables: {len(features)}")
    print(f"Predicciones: {len(prediccion_1)}")
    print(f"Reproducibilidad de carga: {iguales}")
    print(
        "Diferencia máxima:",
        np.max(np.abs(prediccion_1 - prediccion_2))
    )

    if not iguales:
        raise RuntimeError(
            f"Las predicciones de {version} no coinciden"
        )

print("\nVerificación finalizada correctamente.")
