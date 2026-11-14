
from pathlib import Path
import mlflow
import mlflow.sklearn
import joblib

BASE = Path(__file__).resolve().parent

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("RUL_Lab_NASA_FD001")

modelo = joblib.load(
    BASE / "modelos" / "modelo_rul_fd001_v2.pkl"
)

with mlflow.start_run(run_name="Registro_Modelo_V2") as run:
    mlflow.log_param("version_origen", "V2")
    mlflow.set_tag(
        "estado_gobernanza",
        "CANDIDATO A VALIDACION INDEPENDIENTE"
    )
    mlflow.set_tag(
        "despliegue_produccion",
        "NO AUTORIZADO"
    )

    mlflow.sklearn.log_model(
    sk_model=modelo,
    name="modelo_rul",
    registered_model_name="RUL_FD001_RandomForest",
    serialization_format="cloudpickle"
    )

    print("Modelo V2 registrado correctamente.")
    print("Run ID:", run.info.run_id)
