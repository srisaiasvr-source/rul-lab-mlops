
import mlflow
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("RUL_Lab_NASA_FD001")

def cargar_json(nombre):
    with open(BASE / nombre, "r", encoding="utf-8-sig") as f:
        return json.load(f)

repro = cargar_json("evidencia_reproducibilidad_v2.json")
drift = cargar_json("evidencia_drift_automatico.json")
gobernanza = cargar_json("gobernanza_dinamica_v2.json")
metricas = cargar_json("metricas_entrenamiento_v2.json")
comparacion = cargar_json(
    "comparacion_test_oficial_fd001.json"
)

resultados_oficiales = {
    resultado["modelo"]: resultado
    for resultado in comparacion
}

v1_oficial = resultados_oficiales["V1"]
v2_oficial = resultados_oficiales["V2"]
with mlflow.start_run(run_name="RandomForest_V2_MLOps"):

    # Parametros del modelo V2
    mlflow.log_param("dataset", "NASA_CMAPSS_FD001")
    mlflow.log_param("modelo", "RandomForestRegressor")
    mlflow.log_param("version", "V2")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("min_samples_leaf", 2)
    mlflow.log_param("seed", 42)

    # Metricas de validacion del entrenamiento
    
# Metricas automaticas del entrenamiento V2
    mlflow.log_metric(
        "rmse_validacion",
        metricas["rmse_validacion"]
    )

    mlflow.log_metric(
        "mae_validacion",
        metricas["mae_validacion"]
    )

    mlflow.log_metric(
        "r2_validacion",
        metricas["r2_validacion"]
    )

    mlflow.log_metric("rmse_test_v1", v1_oficial["rmse"])
    mlflow.log_metric("rmse_test_v2", v2_oficial["rmse"])

    mlflow.log_metric("mae_test_v1", v1_oficial["mae"])
    mlflow.log_metric("mae_test_v2", v2_oficial["mae"])

    mlflow.log_metric("r2_test_v1", v1_oficial["r2"])
    mlflow.log_metric("r2_test_v2", v2_oficial["r2"])

    mejora_rmse = (
        (v1_oficial["rmse"] - v2_oficial["rmse"])
        / v1_oficial["rmse"]
    ) * 100

    mlflow.log_metric("mejora_rmse_test_pct", mejora_rmse)

    mlflow.set_tag(
        "protocolo_test",
        "NASA_FD001_100_motores_ultimo_ciclo_RUL125"
    )
    # Evidencias MLOps
    mlflow.log_metric(
        "reproducibilidad",
        int(repro["predicciones_equivalentes"])
    )
    mlflow.log_metric(
        "escenarios_criticos",
        gobernanza["escenarios_criticos"]
    )
    mlflow.log_metric(
        "advertencias_drift",
        gobernanza["escenarios_advertencia"]
    )

    mlflow.set_tag(
        "decision_gobernanza",
        gobernanza["decision"]
    )
    mlflow.set_tag(
        "despliegue_produccion",
        gobernanza["despliegue_produccion"]
    )

    for archivo in [
        "metricas_entrenamiento_v2.json",
        "comparacion_test_oficial_fd001.json",
        "evidencia_reproducibilidad_v2.json",
        "evidencia_drift_automatico.json",
        "gobernanza_dinamica_v2.json",
        "decision_promocion_v2.json",
        "evidencia_referencia_v2.json",
        "evidencia_explicabilidad_v2.json",
        "X_train_reference_v2.csv",
        "manifiesto_reproducibilidad.json",
        "ejecucion_pipeline_mlops.json",
    ]:
        ruta = BASE / archivo
        if ruta.exists():
            mlflow.log_artifact(str(ruta))

    # Registrar graficos SHAP una sola vez
    ruta_shap = BASE / "evidencias_shap_v2"

    if ruta_shap.exists():
        mlflow.log_artifacts(
            str(ruta_shap),
            artifact_path="explicabilidad_shap_v2"
        )

print("Experimento V2 registrado correctamente en MLflow.")