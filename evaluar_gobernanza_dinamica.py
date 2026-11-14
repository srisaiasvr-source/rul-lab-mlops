
from pathlib import Path
from datetime import datetime
import json
import sys

BASE = Path(__file__).resolve().parent

# Politica experimental de aceptacion
MAX_DETERIORO_MAE_PCT = 5.0


def cargar(nombre):
    with open(BASE / nombre, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def main():
    print("=== GOBERNANZA DINAMICA MLOPS ===")

    comparacion = cargar(
        "comparacion_test_oficial_fd001.json"
    )
    drift = cargar("evidencia_drift_automatico.json")
    reproducibilidad = cargar(
        "evidencia_reproducibilidad_v2.json"
    )

    modelos = {
        resultado["modelo"]: resultado
        for resultado in comparacion
    }

    v1 = modelos["V1"]
    v2 = modelos["V2"]
    v2_reproducido = modelos["V2_reproducido"]

    # Validar protocolo de evaluacion
    if any(
        modelo["motores"] != 100
        for modelo in (v1, v2, v2_reproducido)
    ):
        raise ValueError(
            "La evaluacion oficial debe contener 100 motores"
        )

    # Calcular variaciones porcentuales
    mejora_rmse_pct = (
        (v1["rmse"] - v2["rmse"]) / v1["rmse"]
    ) * 100

    deterioro_mae_pct = (
        (v2["mae"] - v1["mae"]) / v1["mae"]
    ) * 100

    # Criterios de rendimiento
    criterios_rendimiento = {
        "rmse_mejora": v2["rmse"] < v1["rmse"],
        "r2_mejora": v2["r2"] > v1["r2"],
        "mae_dentro_tolerancia": (
            deterioro_mae_pct <= MAX_DETERIORO_MAE_PCT
        )
    }

    # Reproducibilidad
    reproducible = (
        reproducibilidad["predicciones_equivalentes"]
        is True
    )

    # Verificacion adicional de metricas reproducidas
    tolerancia = 1e-9

    metricas_reproducidas = all(
        abs(v2[metrica] - v2_reproducido[metrica])
        <= tolerancia
        for metrica in ("rmse", "mae", "r2")
    )

    reproducible = reproducible and metricas_reproducidas

    # Monitoreo de drift
    resultados = drift["resultados"]

    if not resultados:
        raise ValueError("No existen escenarios de drift")

    criticos = [
        r for r in resultados
        if r["estado"] == "CRITICO"
    ]

    advertencias = [
        r for r in resultados
        if r["estado"] == "ADVERTENCIA"
    ]

    cumple_rendimiento = all(
        criterios_rendimiento.values()
    )

    # Decision de gobernanza
    if criticos:
        decision = "BLOQUEADO POR DRIFT CRITICO"
    elif not reproducible:
        decision = "BLOQUEADO POR REPRODUCIBILIDAD"
    elif not cumple_rendimiento:
        decision = "NO CANDIDATO POR RENDIMIENTO"
    else:
        decision = "CANDIDATO A VALIDACION INDEPENDIENTE"

    evidencia = {
        "fecha": datetime.now().isoformat(),
        "modelo": "V2",
        "dataset_evaluacion": "NASA_CMAPSS_FD001",
        "motores_test": 100,
        "politica": {
            "max_deterioro_mae_pct": MAX_DETERIORO_MAE_PCT
        },
        "metricas_oficiales": {
            "V1": v1,
            "V2": v2
        },
        "mejora_rmse_pct": mejora_rmse_pct,
        "deterioro_mae_pct": deterioro_mae_pct,
        "criterios_rendimiento": criterios_rendimiento,
        "cumple_rendimiento": cumple_rendimiento,
        "reproducibilidad": reproducible,
        "escenarios_drift": len(resultados),
        "escenarios_criticos": len(criticos),
        "escenarios_advertencia": len(advertencias),
        "revision_advertencias_drift": (
            "PENDIENTE" if advertencias else "NO REQUERIDA"
        ),
        "decision": decision,
        "validacion_independiente": "PENDIENTE",
        "despliegue_produccion": "NO AUTORIZADO"
    }

    salida = BASE / "gobernanza_dinamica_v2.json"

    with open(salida, "w", encoding="utf-8") as f:
        json.dump(evidencia, f, indent=4)

    print("Mejora RMSE (%):", round(mejora_rmse_pct, 4))
    print("Deterioro MAE (%):", round(deterioro_mae_pct, 4))
    print("Criterios rendimiento:", criterios_rendimiento)
    print("Reproducibilidad:", reproducible)
    print("Escenarios criticos:", len(criticos))
    print("Advertencias:", len(advertencias))
    print("Decision:", decision)
    print("Produccion: NO AUTORIZADO")
    print("Evidencia:", salida)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR:", error)
        sys.exit(1)
