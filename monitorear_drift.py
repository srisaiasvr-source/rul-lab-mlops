
from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from scipy.stats import wasserstein_distance
from sklearn.metrics import mean_squared_error

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"

# Cargar modelo V2
modelo = joblib.load(
    MODELOS / "modelo_rul_fd001_v2.pkl"
)

features = list(joblib.load(
    MODELOS / "features_fd001_v2.pkl"
))

# Datos de referencia
referencia = pd.read_csv(
    BASE / "X_train_reference_v2.csv"
)

# Datos de prueba NASA FD001
columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test = pd.read_csv(
    BASE / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columnas
)

rul_final = np.loadtxt(
    BASE / "RUL_FD001.txt"
).reshape(-1)

# Calcular RUL real por ciclo
max_ciclos = test.groupby("unit")["cycle"].transform("max")

test["RUL"] = np.minimum(
    max_ciclos - test["cycle"]
    + test["unit"].map(
        dict(enumerate(rul_final, start=1))
    ),
    125
)

# Predicción original
pred_original = modelo.predict(test[features])

rmse_original = np.sqrt(
    mean_squared_error(test["RUL"], pred_original)
)

resultados = []

for sensor, intensidad in [
    ("sensor_9", 1.0),
    ("sensor_11", -1.0),
    ("sensor_4", 1.0),
    ("sensor_14", 1.0),
    ("sensor_12", -1.0),
]:

    perturbado = test.copy()

    desviacion = referencia[sensor].std()

    perturbado[sensor] += intensidad * desviacion

    # Drift estadístico
    ks_original = ks_2samp(
        referencia[sensor],
        test[sensor]
    ).statistic

    ks_perturbado = ks_2samp(
        referencia[sensor],
        perturbado[sensor]
    ).statistic

    wasserstein_original = wasserstein_distance(
        referencia[sensor],
        test[sensor]
    )

    wasserstein = wasserstein_distance(
        referencia[sensor],
        perturbado[sensor]
    )

    delta_ks = ks_perturbado - ks_original

    delta_wasserstein = (
        wasserstein - wasserstein_original
    )


    # Impacto sobre predicción
    pred_perturbado = modelo.predict(
        perturbado[features]
    )

    rmse_perturbado = np.sqrt(
        mean_squared_error(
            test["RUL"],
            pred_perturbado
        )
    )

    variacion = (
        (rmse_perturbado - rmse_original)
        / rmse_original
    ) * 100

    if ks_perturbado >= 0.30 and variacion >= 20:
        estado = "CRITICO"
    elif ks_perturbado >= 0.30 or variacion >= 10:
        estado = "ADVERTENCIA"
    else:
        estado = "NORMAL"

    resultados.append({
        "sensor": sensor,
        "intensidad": intensidad,
        "ks_original": float(ks_original),
        "ks_perturbado": float(ks_perturbado),
        "wasserstein_original": float(wasserstein_original),
        "wasserstein_perturbado": float(wasserstein),
        "delta_ks": float(delta_ks),
        "delta_wasserstein": float(delta_wasserstein),
        "drift_incrementado": bool(
            delta_ks > 0 or delta_wasserstein > 0
        ),
        "rmse_original": float(rmse_original),
        "rmse_perturbado": float(rmse_perturbado),
        "variacion_rmse_pct": float(variacion),
        "estado": estado
    })

evidencia = {
    "dataset": "NASA C-MAPSS FD001",
    "modelo": "V2",
    "fecha": datetime.now().isoformat(),
    "tipo": "Simulacion controlada de Data Drift",
    "resultados": resultados
}

salida = BASE / "evidencia_drift_automatico.json"

with open(salida, "w", encoding="utf-8") as archivo:
    json.dump(
        evidencia,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\nRESULTADOS DATA DRIFT V2")

for resultado in resultados:
    print(
        resultado["sensor"],
        "KS:", round(resultado["ks_perturbado"], 4),
        "RMSE:", round(resultado["rmse_perturbado"], 4),
        "Variacion:",
        round(resultado["variacion_rmse_pct"], 2),
        "%",
        "Estado:", resultado["estado"]
    )

print("\nEvidencia guardada:", salida)
