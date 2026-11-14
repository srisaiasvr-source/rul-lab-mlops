
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

nombre = "RUL_FD001_RandomForest"
version = "1"

client.set_registered_model_alias(
    name=nombre,
    alias="candidate",
    version=version
)

modelo = client.get_model_version_by_alias(
    name=nombre,
    alias="candidate"
)

print("GOBERNANZA MODEL REGISTRY")
print("Modelo:", modelo.name)
print("Versión:", modelo.version)
print("Alias: candidate")
print("Estado: VALIDACIÓN INDEPENDIENTE PENDIENTE")
print("Producción: NO AUTORIZADO")
print("ALIAS ASIGNADO CORRECTAMENTE")
