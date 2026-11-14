r"""Análisis pareado V1/V2 por motor con NASA Score y bootstrap.

Ejecutar en rul_local_web:
    .\.venv\Scripts\python.exe .\evaluar_significancia_v1_v2.py

Requiere resultados_cientificos_fd001/01_predicciones_y_errores_por_motor.csv.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
OUT = BASE / "resultados_cientificos_fd001"
SEED = 42
REPLICAS = 10000


def nasa_score_individual(error):
    """Error = RUL_predicho - RUL_real; sobreestimación se penaliza con /10."""
    e = np.asarray(error, dtype=float)
    return np.where(e < 0, np.expm1(-e / 13.0), np.expm1(e / 10.0))


def estadisticos(y, p):
    error = p - y
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "NASA_Score_total": float(nasa_score_individual(error).sum()),
        "sobreestimaciones": int((error > 0).sum()),
        "sobreestimaciones_mayores_20": int((error > 20).sum()),
        "sobreestimaciones_mayores_30": int((error > 30).sum()),
        "magnitud_media_sobreestimacion": float(error[error > 0].mean()) if (error > 0).any() else 0.0,
        "error_maximo_positivo": float(max(0, error.max())),
    }


def main():
    origen = OUT / "01_predicciones_y_errores_por_motor.csv"
    if not origen.is_file():
        raise FileNotFoundError("Primero ejecuta generar_resultados_cientificos.py.")
    df = pd.read_csv(origen, encoding="utf-8-sig")
    necesarios = ["motor", "RUL_real_cap125", "pred_V1", "pred_V2"]
    if any(c not in df.columns for c in necesarios):
        raise ValueError(f"El CSV debe incluir: {necesarios}")
    if df.motor.duplicated().any() or len(df) != 100:
        raise ValueError("Se esperan exactamente 100 motores únicos: último ciclo de cada motor.")
    if df[necesarios].isna().any().any():
        raise ValueError("Hay valores faltantes; se detiene la comparación.")

    y = df.RUL_real_cap125.to_numpy(dtype=float)
    p1 = df.pred_V1.to_numpy(dtype=float)
    p2 = df.pred_V2.to_numpy(dtype=float)
    m1 = estadisticos(y, p1)
    m2 = estadisticos(y, p2)

    # Remuestreamos MOTORES, manteniendo juntas las dos predicciones por motor.
    rng = np.random.default_rng(SEED)
    n = len(y)
    deltas = {"RMSE": np.empty(REPLICAS), "MAE": np.empty(REPLICAS),
              "NASA_Score_medio": np.empty(REPLICAS),
              "sobreestimacion_mayor_20_pct": np.empty(REPLICAS)}
    e1, e2 = p1 - y, p2 - y
    for b in range(REPLICAS):
        indices = rng.integers(0, n, size=n)
        a, c = e1[indices], e2[indices]
        # Diferencia V2 - V1: valores negativos = mejora V2.
        deltas["RMSE"][b] = np.sqrt(np.mean(c*c)) - np.sqrt(np.mean(a*a))
        deltas["MAE"][b] = np.mean(np.abs(c)) - np.mean(np.abs(a))
        deltas["NASA_Score_medio"][b] = np.mean(nasa_score_individual(c)) - np.mean(nasa_score_individual(a))
        deltas["sobreestimacion_mayor_20_pct"][b] = 100 * ((c > 20).mean() - (a > 20).mean())

    observados = {
        "RMSE": m2["RMSE"] - m1["RMSE"],
        "MAE": m2["MAE"] - m1["MAE"],
        "NASA_Score_medio": (m2["NASA_Score_total"] - m1["NASA_Score_total"]) / n,
        "sobreestimacion_mayor_20_pct": 100 * (
            m2["sobreestimaciones_mayores_20"] - m1["sobreestimaciones_mayores_20"]
        ) / n,
    }
    resumen = []
    for nombre, v in deltas.items():
        inferior, superior = np.quantile(v, [0.025, 0.975])
        resumen.append({
            "Indicador_V2_menos_V1": nombre,
            "Diferencia_observada": observados[nombre],
            "IC95_inferior": float(inferior),
            "IC95_superior": float(superior),
            "IC95_excluye_cero": bool(inferior > 0 or superior < 0),
        })

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(resumen).to_csv(OUT / "05_bootstrap_pareado_v1_v2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"modelo": "V1", **m1}, {"modelo": "V2", **m2}]).to_csv(
        OUT / "06_nasa_score_y_sobreestimaciones.csv", index=False, encoding="utf-8-sig"
    )
    df_sens = df[["motor", "RUL_real_cap125", "pred_V1", "pred_V2"]].copy()
    df_sens["NASA_Score_V1"] = nasa_score_individual(e1)
    df_sens["NASA_Score_V2"] = nasa_score_individual(e2)
    df_sens["sobreestimacion_mayor_20_V1"] = e1 > 20
    df_sens["sobreestimacion_mayor_20_V2"] = e2 > 20
    df_sens.to_csv(OUT / "07_nasa_score_por_motor.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for nombre in ["RMSE", "MAE"]:
        x = deltas[nombre]
        ax.hist(x, bins=45, alpha=0.5, density=True, label=f"Diferencia {nombre}")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="V2 − V1 (ciclos; negativo favorece a V2)",
           ylabel="Densidad", title="Bootstrap pareado por motor (10 000 remuestreos)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "06_bootstrap_diferencias_rmse_mae.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    resultado = {
        "dataset": "NASA C-MAPSS FD001",
        "unidad": "100 motores; último ciclo; RUL truncado a 125",
        "semilla": SEED,
        "replicas_bootstrap": REPLICAS,
        "metodo": "Bootstrap pareado por motor, percentiles 2.5 y 97.5",
        "NASA_Score": "sum(exp(-error/13)-1 si error<0; exp(error/10)-1 si error>=0)",
        "V1": m1, "V2": m2,
        "diferencias_V2_menos_V1": resumen,
        "advertencias": [
            "Los IC son exploratorios y no corrigen selección de modelos previa con el test.",
            "La exclusión del cero no equivale a validación externa ni certificación aeronáutica.",
            "El NASA Score es suma sobre 100 motores y penaliza más la sobreestimación.",
            "RUL truncado a 125: comparar solo con experimentos que utilicen el mismo protocolo.",
        ],
    }
    (OUT / "comparacion_estadistica_v1_v2.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== COMPARACIÓN ESTADÍSTICA V1 VS V2 ===")
    print(pd.DataFrame([{"modelo": "V1", **m1}, {"modelo": "V2", **m2}]).to_string(index=False))
    print("\nDiferencias V2 - V1; negativo favorece a V2:")
    print(pd.DataFrame(resumen).to_string(index=False))
    print("\nResultados guardados en:", OUT)


if __name__ == "__main__":
    main()
