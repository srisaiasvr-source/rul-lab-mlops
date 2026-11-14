r"""Genera tablas y figuras reproducibles del test NASA C-MAPSS FD001.

Uso (desde la carpeta rul_local_web):
    .\.venv\Scripts\python.exe .\generar_resultados_cientificos.py

Los modelos deben ser archivos propios y confiables: joblib/pickle ejecuta código al cargar.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE = Path(__file__).resolve().parent
SALIDA = BASE / "resultados_cientificos_fd001"
MODELOS = BASE / "modelos"
RUL_MAX = 125


def leer_test():
    columnas = (["motor", "ciclo"] + [f"op_setting_{i}" for i in range(1, 4)]
                + [f"sensor_{i}" for i in range(1, 22)])
    test = pd.read_csv(BASE / "test_FD001.txt", sep=r"\s+", header=None)
    if test.shape[1] != len(columnas):
        raise ValueError(f"Test FD001: se esperaban {len(columnas)} columnas, hay {test.shape[1]}.")
    test.columns = columnas
    return test


def cargar_version(nombre):
    ruta_modelo = MODELOS / f"modelo_rul_fd001_{nombre.lower()}.pkl"
    ruta_features = MODELOS / f"features_fd001_{nombre.lower()}.pkl"
    with warnings.catch_warnings(record=True) as alertas:
        warnings.simplefilter("always")
        modelo = joblib.load(ruta_modelo)
    for alerta in alertas:
        print(f"ADVERTENCIA {nombre}: {alerta.message}")
    features = list(joblib.load(ruta_features))
    return modelo, features


def obtener_predicciones(test, rul_oficial):
    ids = sorted(test.motor.unique().tolist())
    if len(ids) != len(rul_oficial):
        raise ValueError("El número de motores y las filas de RUL_FD001 no coincide.")
    # La evaluación oficial considera solamente el ÚLTIMO ciclo de cada motor.
    ultimo = test.sort_values(["motor", "ciclo"]).groupby("motor").tail(1).copy()
    ultimo = ultimo.sort_values("motor").reset_index(drop=True)
    ultimo["RUL_real_oficial"] = np.asarray(rul_oficial, dtype=float)
    ultimo["RUL_real_cap125"] = np.minimum(ultimo["RUL_real_oficial"], RUL_MAX)

    for version in ["V1", "V2"]:
        modelo, features = cargar_version(version)
        faltantes = [f for f in features if f not in ultimo.columns]
        if faltantes:
            raise ValueError(f"Variables faltantes en {version}: {faltantes}")
        ultimo[f"pred_{version}"] = modelo.predict(ultimo[features])
        ultimo[f"error_{version}"] = ultimo[f"pred_{version}"] - ultimo["RUL_real_cap125"]
        ultimo[f"error_abs_{version}"] = ultimo[f"error_{version}"].abs()
    return ultimo


def tabla_metricas(df):
    filas = []
    y = df["RUL_real_cap125"].to_numpy()
    for version in ["V1", "V2"]:
        p = df[f"pred_{version}"].to_numpy()
        filas.append({
            "Modelo": version,
            "Motores": len(df),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)),
            "Sobreestima_motores": int(np.sum(p > y)),
            "Subestima_motores": int(np.sum(p < y)),
        })
    return pd.DataFrame(filas)


def guardar_figura(nombre):
    plt.tight_layout()
    plt.savefig(SALIDA / nombre, dpi=300, bbox_inches="tight")
    plt.close()


def graficos(df, metricas, drift):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(metricas))
    ax.bar(x - .18, metricas.RMSE, width=.36, label="RMSE")
    ax.bar(x + .18, metricas.MAE, width=.36, label="MAE")
    ax.set_xticks(x, metricas.Modelo)
    ax.set_ylabel("Error (ciclos)")
    ax.set_title("Evaluación NASA FD001: último ciclo de 100 motores")
    ax.legend()
    guardar_figura("01_comparacion_rmse_mae.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    y = df.RUL_real_cap125
    ax.scatter(y, df.pred_V1, s=18, alpha=.65, label="V1")
    ax.scatter(y, df.pred_V2, s=18, alpha=.65, label="V2")
    lim_max = float(max(y.max(), df.pred_V1.max(), df.pred_V2.max())) + 5
    ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1, label="Predicción perfecta")
    ax.set(xlabel="RUL real truncado (ciclos)", ylabel="RUL estimado (ciclos)",
           title="RUL real frente a predicho")
    ax.legend()
    guardar_figura("02_rul_real_vs_predicho.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df.error_V1, bins=18, alpha=.60, label="V1")
    ax.hist(df.error_V2, bins=18, alpha=.60, label="V2")
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Error firmado: predicho − real (ciclos)",
           ylabel="Cantidad de motores", title="Distribución de errores por motor")
    ax.legend()
    guardar_figura("03_distribucion_errores.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    peor = df.nlargest(15, "error_abs_V2").sort_values("error_abs_V2")
    ax.barh(peor.motor.astype(str), peor.error_abs_V2)
    ax.set(xlabel="Error absoluto V2 (ciclos)", ylabel="Motor",
           title="15 motores con mayor error absoluto (V2)")
    guardar_figura("04_top15_errores_v2.png")

    if drift is not None and not drift.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        etiquetas = drift["sensor"].astype(str) + " (" + drift["intensidad"].astype(str) + "σ)"
        colores = ["#dc2626" if e.upper() in ("CRITICO", "CRÍTICO") else "#d97706"
                   for e in drift.estado.astype(str)]
        ax.bar(etiquetas, drift.variacion_rmse_pct, color=colores)
        ax.axhline(0, color="#374151", linewidth=.8)
        ax.set(xlabel="Escenario de perturbación simulada",
               ylabel="Variación del RMSE (%)", title="Sensibilidad del modelo V2 a Data Drift simulado")
        plt.xticks(rotation=25, ha="right")
        guardar_figura("05_drift_variacion_rmse.png")


def leer_drift():
    archivo = BASE / "evidencia_drift_automatico.json"
    if not archivo.exists():
        print("AVISO: no existe evidencia_drift_automatico.json; se omite tabla de drift.")
        return None
    datos = json.loads(archivo.read_text(encoding="utf-8-sig"))
    df = pd.DataFrame(datos.get("resultados", []))
    requeridas = {"sensor", "intensidad", "variacion_rmse_pct", "estado"}
    if df.empty or not requeridas.issubset(df.columns):
        print("AVISO: evidencia de drift incompleta; se omiten sus gráficos.")
        return None
    return df


def main():
    for nombre in ["test_FD001.txt", "RUL_FD001.txt"]:
        if not (BASE / nombre).is_file():
            raise FileNotFoundError(f"Falta {nombre} en la carpeta de RUL Lab.")
    SALIDA.mkdir(exist_ok=True)
    test = leer_test()
    rul = np.loadtxt(BASE / "RUL_FD001.txt").reshape(-1)
    df = obtener_predicciones(test, rul)
    metricas = tabla_metricas(df)
    drift = leer_drift()

    columnas = ["motor", "ciclo", "RUL_real_oficial", "RUL_real_cap125",
                "pred_V1", "pred_V2", "error_V1", "error_V2",
                "error_abs_V1", "error_abs_V2"]
    df[columnas].to_csv(SALIDA / "01_predicciones_y_errores_por_motor.csv", index=False, encoding="utf-8-sig")
    metricas.to_csv(SALIDA / "02_metricas_test_oficial.csv", index=False, encoding="utf-8-sig")
    df.nlargest(15, "error_abs_V2")[columnas].to_csv(
        SALIDA / "03_motores_mayor_error_v2.csv", index=False, encoding="utf-8-sig")
    if drift is not None:
        drift.to_csv(SALIDA / "04_escenarios_drift_simulado.csv", index=False, encoding="utf-8-sig")
    graficos(df, metricas, drift)

    reporte = {
        "fecha": datetime.now().isoformat(),
        "dataset": "NASA C-MAPSS FD001",
        "unidad_evaluacion": "último ciclo de cada motor",
        "motores": int(len(df)),
        "objetivo": "RUL oficial truncado a 125 ciclos",
        "metricas": metricas.to_dict(orient="records"),
        "mejora_rmse_v2_pct": float(
            (metricas.iloc[0].RMSE - metricas.iloc[1].RMSE) / metricas.iloc[0].RMSE * 100
        ),
        "limitaciones": [
            "El conjunto test oficial se ha utilizado en análisis previos y no constituye validación independiente adicional.",
            "Los escenarios de drift son perturbaciones artificiales, no concept drift observado.",
            "Un resultado global favorable no elimina errores individuales ni certifica seguridad aeronáutica.",
            "Verificar compatibilidad de versiones scikit-learn al cargar modelos serializados.",
        ],
    }
    (SALIDA / "resumen_resultados.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== RESULTADOS CIENTÍFICOS FD001 ===")
    print(metricas.to_string(index=False))
    print(f"\nMejora RMSE V2: {reporte['mejora_rmse_v2_pct']:.2f} %")
    print("Resultados guardados en:", SALIDA)


if __name__ == "__main__":
    main()
