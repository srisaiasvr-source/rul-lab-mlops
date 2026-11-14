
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
RUL_MAX = 125

columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Cargar datos oficiales de prueba
test = pd.read_csv(
    BASE / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columnas
)

rul = pd.read_csv(
    BASE / "RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

# Seleccionar ultimo ciclo registrado de cada motor
final = (
    test.sort_values(["unit", "cycle"])
    .groupby("unit")
    .tail(1)
    .copy()
)

# Asignar RUL real del archivo oficial
rul["unit"] = np.arange(1, len(rul) + 1)
final = final.merge(rul, on="unit", validate="one_to_one")

# Aplicar mismo limite utilizado en entrenamiento
final["RUL_real"] = final["RUL"].clip(upper=RUL_MAX)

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
predicciones = final[["unit", "RUL_real"]].copy()

for nombre, (archivo_modelo, archivo_features) in modelos.items():

    modelo = joblib.load(MODELOS / archivo_modelo)
    features = list(joblib.load(MODELOS / archivo_features))

    pred = modelo.predict(final[features])

    resultados.append({
        "modelo": nombre,
        "motores": len(final),
        "rmse": float(np.sqrt(mean_squared_error(
            final["RUL_real"], pred
        ))),
        "mae": float(mean_absolute_error(
            final["RUL_real"], pred
        )),
        "r2": float(r2_score(
            final["RUL_real"], pred
        ))
    })

    predicciones[nombre] = pred

df = pd.DataFrame(resultados)

print("\n=== EVALUACION TEST OFICIAL NASA FD001 ===")
print(df.to_string(index=False))

# Comprobar equivalencia de predicciones V2
diferencia = np.max(np.abs(
    predicciones["V2"] -
    predicciones["V2_reproducido"]
))

print(f"\nDiferencia maxima V2: {diferencia:.12g}")

# Guardar resultados sin sobrescribir evidencias previas
ruta_json = BASE / "comparacion_test_oficial_fd001.json"
ruta_csv = BASE / "predicciones_comparacion_test_fd001.csv"

with open(ruta_json, "w", encoding="utf-8") as f:
    json.dump(resultados, f, indent=4)

predicciones.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig"
)

print("\nEvidencias guardadas correctamente.")
