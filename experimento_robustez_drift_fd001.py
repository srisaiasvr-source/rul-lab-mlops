r"""Experimento factorial controlado de drift y sensibilidad para NASA FD001.

Ejecutar desde rul_local_web:
    .\.venv\Scripts\python.exe .\experimento_robustez_drift_fd001.py

No modifica modelos ni archivos de evidencia anteriores.
"""

from pathlib import Path
from datetime import datetime
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


BASE = Path(__file__).resolve().parent
OUT = BASE / "resultados_cientificos_fd001" / "robustez_drift"
SENSORES = ["sensor_4", "sensor_9", "sensor_11", "sensor_12", "sensor_14"]
INTENSIDADES = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
UMBRAL_KS = 0.30
UMBRAL_RMSE_ADVERTENCIA = 10.0
UMBRAL_RMSE_CRITICO = 20.0


def nasa_score(y, p):
    error = np.asarray(p) - np.asarray(y)
    return float(np.where(error < 0, np.expm1(-error / 13), np.expm1(error / 10)).sum())


def cargar_datos():
    columnas = (["motor", "ciclo"] + [f"op_setting_{i}" for i in range(1, 4)]
                + [f"sensor_{i}" for i in range(1, 22)])
    test = pd.read_csv(BASE / "test_FD001.txt", sep=r"\s+", header=None)
    if test.shape[1] != len(columnas):
        raise ValueError(f"Test FD001: {test.shape[1]} columnas; se esperaban 26.")
    test.columns = columnas
    referencia_path = BASE / "X_train_reference_v2.csv"
    if not referencia_path.exists():
        raise FileNotFoundError("Falta X_train_reference_v2.csv; ejecuta generar_referencia_v2.py.")
    referencia = pd.read_csv(referencia_path)
    features = list(joblib.load(BASE / "modelos" / "features_fd001_v2.pkl"))
    if not set(features).issubset(test.columns) or not set(SENSORES).issubset(referencia.columns):
        raise ValueError("Los sensores/variables no coinciden con los datos de referencia.")
    with warnings.catch_warnings(record=True) as advertencias:
        warnings.simplefilter("always")
        modelo = joblib.load(BASE / "modelos" / "modelo_rul_fd001_v2.pkl")
    for aviso in advertencias:
        print("ADVERTENCIA al cargar modelo:", aviso.message)
    ultimo = test.sort_values(["motor", "ciclo"]).groupby("motor").tail(1)
    ultimo = ultimo.sort_values("motor").reset_index(drop=True)
    y = np.loadtxt(BASE / "RUL_FD001.txt").reshape(-1)
    if len(y) != len(ultimo) or len(y) != 100:
        raise ValueError("Se requieren los 100 motores del test FD001 oficial.")
    y = np.minimum(y.astype(float), 125)
    return test, referencia, ultimo, y, modelo, features


def main():
    test, referencia, ultimo, y, modelo, features = cargar_datos()
    OUT.mkdir(parents=True, exist_ok=True)
    pred_base = modelo.predict(ultimo[features])
    rmse_base = float(np.sqrt(np.mean((pred_base - y) ** 2)))
    nasa_base = nasa_score(y, pred_base)
    filas = []

    for sensor in SENSORES:
        sd = float(referencia[sensor].std(ddof=1))
        if sd <= 0 or not np.isfinite(sd):
            raise ValueError(f"Desviación estándar inválida del sensor: {sensor}")
        ks_sin_cambio = float(ks_2samp(referencia[sensor], test[sensor]).statistic)
        w_sin_cambio = float(wasserstein_distance(referencia[sensor], test[sensor]))

        for intensidad in INTENSIDADES:
            # Perturbamos de forma consistente la distribución del test y
            # sus últimos ciclos (que son las filas de evaluación predictiva).
            prueba_perturbada = test[sensor].to_numpy(dtype=float) + intensidad * sd
            ultimo_perturbado = ultimo[features].copy()
            ultimo_perturbado[sensor] += intensidad * sd
            pred = modelo.predict(ultimo_perturbado)
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
            mae = float(np.mean(np.abs(pred - y)))
            nasa = nasa_score(y, pred)
            ks = float(ks_2samp(referencia[sensor], prueba_perturbada).statistic)
            w = float(wasserstein_distance(referencia[sensor], prueba_perturbada))
            variacion_rmse = 100 * (rmse - rmse_base) / rmse_base
            variacion_nasa = 100 * (nasa - nasa_base) / nasa_base if nasa_base else np.nan

            # Umbrales académicos exploratorios: no son normas aeronáuticas.
            incremento_ks = max(0.0, ks - ks_sin_cambio)
            drift_inducido = abs(intensidad) > 0 and incremento_ks >= UMBRAL_KS
            if drift_inducido and variacion_rmse >= UMBRAL_RMSE_CRITICO:
                estado = "CRITICO"
            elif drift_inducido or variacion_rmse >= UMBRAL_RMSE_ADVERTENCIA:
                estado = "ADVERTENCIA"
            else:
                estado = "NORMAL"

            filas.append({
                "sensor": sensor, "intensidad_sigma": intensidad,
                "desviacion_estandar_referencia": sd,
                "ks_sin_perturbacion": ks_sin_cambio,
                "ks_perturbado": ks, "delta_ks": ks - ks_sin_cambio,
                "wasserstein_sin_perturbacion": w_sin_cambio,
                "wasserstein_perturbado": w,
                "delta_wasserstein": w - w_sin_cambio,
                "rmse_base": rmse_base, "rmse_perturbado": rmse,
                "mae_perturbado": mae,
                "variacion_rmse_pct": variacion_rmse,
                "nasa_score_base": nasa_base,
                "nasa_score_perturbado": nasa,
                "variacion_nasa_pct": variacion_nasa,
                "sobreestimaciones_mayores_20": int(np.sum(pred - y > 20)),
                "estado_exploratorio": estado,
            })

    df = pd.DataFrame(filas)
    df.to_csv(OUT / "sensibilidad_drift_35_escenarios.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    for sensor, bloque in df.groupby("sensor", sort=False):
        ax.plot(bloque.intensidad_sigma, bloque.variacion_rmse_pct,
                marker="o", linewidth=1.8, label=sensor)
    ax.axhline(0, linewidth=1, color="black")
    ax.axhline(UMBRAL_RMSE_CRITICO, linestyle="--", color="#b91c1c",
               label="Umbral exploratorio de +20 % RMSE")
    ax.set(xlabel="Sesgo artificial aplicado (desviaciones estándar)",
           ylabel="Variación del RMSE frente a baseline (%)",
           title="Sensibilidad del RUL ante drift simulado · NASA FD001")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "robustez_drift_rmse_300dpi.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    for sensor, bloque in df.groupby("sensor", sort=False):
        ax.plot(bloque.intensidad_sigma, bloque.variacion_nasa_pct,
                marker="o", linewidth=1.8, label=sensor)
    ax.axhline(0, linewidth=1, color="black")
    ax.set(xlabel="Sesgo artificial (desviaciones estándar)",
           ylabel="Variación de NASA Score (%)",
           title="Impacto del drift simulado en el NASA Score")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "robustez_drift_nasa_300dpi.png", dpi=300)
    plt.close(fig)

    resumen = {
        "fecha": datetime.now().isoformat(),
        "dataset": "NASA C-MAPSS FD001",
        "modelo": "Random Forest V2",
        "evaluacion": "último ciclo de 100 motores; RUL real truncado a 125",
        "referencia_drift": "16527 registros de entrenamiento (archivo X_train_reference_v2.csv)",
        "intensidades_sigma": INTENSIDADES,
        "sensores": SENSORES,
        "escenarios": len(df),
        "rmse_baseline": rmse_base,
        "nasa_score_baseline": nasa_base,
        "estados": df.estado_exploratorio.value_counts().to_dict(),
        "regla_gobernanza_exploratoria": {
            "drift_inducido": "intensidad distinta de 0 y delta_KS >= 0.30",
            "critico": "drift inducido y degradación RMSE >= 20%",
            "advertencia": "drift inducido o degradación RMSE >= 10%",
        },
        "limitaciones": [
            "Los umbrales de esta evaluación son exploratorios y no certificados.",
            "Perturbaciones sintéticas de sensores: no demuestran Concept Drift real.",
            "La prueba oficial ya se ha empleado en decisiones previas; no constituye validación independiente nueva.",
            "El drift estadístico se mide en todos los ciclos del test, pero RMSE y NASA Score en el último ciclo de cada motor.",
            "La decisión de este experimento no reemplaza la gobernanza registrada en gobernanza_dinamica_v2.json.",
        ],
    }
    (OUT / "resumen_robustez_drift.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== EXPERIMENTO DE ROBUSTEZ V2 · NASA FD001 ===")
    print(f"Baseline RMSE: {rmse_base:.4f} | NASA Score: {nasa_base:.2f}")
    print(f"Escenarios evaluados: {len(df)}")
    print("Estados:", resumen["estados"])
    print("\nCasos con mayor degradación del RMSE:")
    cols = ["sensor", "intensidad_sigma", "ks_perturbado", "delta_ks",
            "rmse_perturbado", "variacion_rmse_pct", "variacion_nasa_pct", "estado_exploratorio"]
    print(df.sort_values("variacion_rmse_pct", ascending=False)[cols].head(10).to_string(index=False))
    print("\nArchivos generados en:", OUT)


if __name__ == "__main__":
    main()
