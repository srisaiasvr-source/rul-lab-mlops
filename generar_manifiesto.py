
from pathlib import Path
from datetime import datetime
import hashlib
import json
import platform
import sys

import numpy
import pandas
import sklearn
import mlflow
import joblib

BASE = Path(__file__).resolve().parent


def sha256_archivo(ruta):
    if not ruta.is_file():
        return None

    hash_obj = hashlib.sha256()

    with ruta.open("rb") as archivo:
        for bloque in iter(
            lambda: archivo.read(1024 * 1024),
            b""
        ):
            hash_obj.update(bloque)

    return hash_obj.hexdigest()


archivos = {
    "datos": [
        "train_FD001.txt",
        "test_FD001.txt",
        "RUL_FD001.txt",
        "X_train_reference.csv",
        "X_train_reference_v2.csv",
    ],
    "modelos": [
        "modelos/modelo_rul_fd001_v1.pkl",
        "modelos/modelo_rul_fd001_v2.pkl",
        "modelos/modelo_rul_fd001_v2_reproducido.pkl",
        "modelos/features_fd001_v1.pkl",
        "modelos/features_fd001_v2.pkl",
        "modelos/features_fd001_v2_reproducido.pkl"
    ],
    "scripts": [
        "reproducir_entrenamiento_v2.py",
        "comparar_reproduccion_v2.py",
        "evaluar_modelos_test_oficial.py",
        "generar_referencia_v2.py",
        "monitorear_drift.py",
        "validar_promocion.py",
        "evaluar_gobernanza_dinamica.py",
        "generar_manifiesto.py",
        "registrar_experimento_mlflow.py",
        "generar_explicabilidad_v2.py",
    ],
     "evidencias": [
        "metricas_entrenamiento_v2.json",
        "comparacion_test_oficial_fd001.json",
        "comparacion_modelos_validacion.json",
        "evidencia_reproducibilidad_v2.json",
        "evidencia_drift_automatico.json",
        "decision_promocion_v2.json",
        "evidencia_referencia_v2.json",
        "evidencia_explicabilidad_v2.json",
        "gobernanza_dinamica_v2.json",
    ],
    "graficos_shap": [
        "evidencias_shap_v2/01_shap_bar_global_v2.png",
        "evidencias_shap_v2/02_shap_beeswarm_global_v2.png",
        "evidencias_shap_v2/03_shap_waterfall_motor50_v2.png",
    ],
    "dependencias": [
        "requirements_lock.txt",
    ],
}


manifiesto = {
    "proyecto": "RUL Lab - MLOps",
    "dataset": "NASA C-MAPSS FD001",
    "fecha": datetime.now().isoformat(),
    "entorno": {
        "python": platform.python_version(),
        "ejecutable_python": sys.executable,
        "sistema_operativo": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "mlflow": mlflow.__version__,
        "joblib": joblib.__version__
    },
    "protocolo": {
        "entrenamiento": "80 motores",
        "validacion": "20 motores",
        "test_oficial": "100 motores, ultimo ciclo",
        "rul_max": 125,
        "seed": 42
    },
    "gobernanza": {
        "promocion_automatica": False,
        "despliegue_produccion": "NO AUTORIZADO"
    },
    "archivos": {}
}


for categoria, nombres in archivos.items():
    manifiesto["archivos"][categoria] = {}

    for nombre in nombres:
        ruta = BASE / nombre

        manifiesto["archivos"][categoria][nombre] = {
            "existe": ruta.is_file(),
            "tamano_bytes": (
                ruta.stat().st_size
                if ruta.is_file()
                else None
            ),
            "sha256": sha256_archivo(ruta)
        }


salida = BASE / "manifiesto_reproducibilidad.json"

with salida.open("w", encoding="utf-8") as archivo:
    json.dump(
        manifiesto,
        archivo,
        indent=4,
        ensure_ascii=False
    )


print("\n=== MANIFIESTO DE REPRODUCIBILIDAD ===")

print("Python:", platform.python_version())
print("scikit-learn:", sklearn.__version__)
print("MLflow:", mlflow.__version__)

faltantes = []

for categoria, elementos in manifiesto["archivos"].items():
    print(f"\n[{categoria.upper()}]")

    for nombre, datos in elementos.items():
        estado = "OK" if datos["existe"] else "FALTANTE"
        print(f"{estado}: {nombre}")

        if not datos["existe"]:
            faltantes.append(nombre)

print("\nArchivos faltantes:", len(faltantes))
print("Manifiesto:", salida)
