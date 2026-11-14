
from pathlib import Path
import json
import sys

BASE = Path(__file__).resolve().parent
RUTA = BASE / "decision_promocion_v2.json"

def main():
    print("=== VALIDACION DE GOBERNANZA MLOPS ===")

    with open(RUTA, "r", encoding="utf-8-sig") as f:
        datos = json.load(f)

    criterios = datos["criterios"]

    mejora_rmse = datos["rmse_v2"] < datos["rmse_v1"]
    mejora_r2 = datos["r2_v2"] >= datos["r2_v1"]
    mejora_robustez = (
        datos["reduccion_media_degradacion_pp"] > 0
        and datos["escenarios_comparados"] >= 2
    )

    resultados = {
        "mejora_rmse": mejora_rmse,
        "mejora_r2": mejora_r2,
        "mejora_robustez": mejora_robustez
    }

    for criterio, cumple in resultados.items():
        print(f"{criterio}: {cumple}")

        if criterios.get(criterio) != cumple:
            raise ValueError(
                f"Inconsistencia en criterio: {criterio}"
            )

    candidato = all(resultados.values())

    if candidato:
        decision = "CANDIDATO A PROMOCION"
    else:
        decision = "NO CANDIDATO"

    if datos["decision"] != decision:
        raise ValueError("Decision inconsistente")

    if datos["validacion_independiente"] != "PENDIENTE":
        raise ValueError("Revisar validacion independiente")

    if datos["despliegue_produccion"] != "NO AUTORIZADO":
        raise ValueError("Despliegue no permitido")

    print(f"\nDecision: {decision}")
    print("Validacion independiente: PENDIENTE")
    print("Despliegue a produccion: NO AUTORIZADO")
    print("GOBERNANZA VALIDADA")

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}")
        sys.exit(1)
