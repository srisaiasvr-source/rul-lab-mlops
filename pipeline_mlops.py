
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import json

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "ejecucion_pipeline_mlops.json"


def guardar_evidencia(evidencia):
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(
            evidencia,
            f,
            indent=4,
            ensure_ascii=False
        )


def ejecutar(nombre, archivo):
    print(f"\n=== {nombre} ===", flush=True)

    resultado = subprocess.run(
        [sys.executable, str(BASE / archivo)],
        cwd=BASE,
        check=True
    )

    return resultado.returncode


def main():
    inicio = datetime.now()

    print("INICIANDO PIPELINE MLOPS FD001")

    pasos = [
    (
        "Reproduccion del entrenamiento V2",
        "reproducir_entrenamiento_v2.py"
    ),
    (
        "Validacion de reproducibilidad",
        "comparar_reproduccion_v2.py"
    ),
    (
        "Evaluacion oficial NASA FD001",
        "evaluar_modelos_test_oficial.py"
    ),
    (
        "Generacion de referencia de entrenamiento V2",
        "generar_referencia_v2.py"
    ),
    (
        "Monitoreo automatico de Data Drift",
        "monitorear_drift.py"
    ),
    (
        "Generacion de explicabilidad SHAP V2",
        "generar_explicabilidad_v2.py"
    ),
    (
        "Validacion de gobernanza historica",
        "validar_promocion.py"
    ),
    (
        "Evaluacion de gobernanza dinamica",
        "evaluar_gobernanza_dinamica.py"
    ),
    (
        "Generacion del manifiesto de reproducibilidad",
        "generar_manifiesto.py"
    ),
    (
        "Registro de experimento en MLflow",
        "registrar_experimento_mlflow.py"
    )
]

    evidencia = {
        "pipeline": "MLOps FD001",
        "inicio": inicio.isoformat(),
        "fin": None,
        "estado": "EN EJECUCION",
        "pasos_ejecutados": [],
        "pasos_pendientes": [
            nombre for nombre, _ in pasos
        ],
        "promocion_automatica": False
    }

    guardar_evidencia(evidencia)

    try:
        for indice, (nombre, archivo) in enumerate(pasos):

            # Guardar evidencia antes del registro MLflow
            if archivo == "registrar_experimento_mlflow.py":
                evidencia["estado"] = (
                    "ETAPAS TECNICAS COMPLETADAS"
                )
                evidencia["fin_etapas_tecnicas"] = (
                    datetime.now().isoformat()
                )
                guardar_evidencia(evidencia)

            ejecutar(nombre, archivo)

            evidencia["pasos_ejecutados"].append(nombre)
            evidencia["pasos_pendientes"] = [
                n for n, _ in pasos[indice + 1:]
            ]

            guardar_evidencia(evidencia)

        evidencia["estado"] = "COMPLETADO"
        evidencia["fin"] = datetime.now().isoformat()

        guardar_evidencia(evidencia)

        print("\nPIPELINE FINALIZADO CORRECTAMENTE")
        print(f"Evidencia: {SALIDA}")

    except Exception as error:

        evidencia["estado"] = "FALLIDO"
        evidencia["fin"] = datetime.now().isoformat()
        evidencia["error"] = str(error)

        guardar_evidencia(evidencia)

        print("\nPIPELINE DETENIDO POR ERROR")
        print("Detalle:", error)

        sys.exit(1)


if __name__ == "__main__":
    main()
