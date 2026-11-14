import joblib
import pandas as pd
import numpy as np
import sklearn

modelo = joblib.load("modelos/modelo_rul_fd001_v1.pkl")
features = joblib.load("modelos/features_fd001_v1.pkl")

datos = pd.read_csv("X_train_reference_v2.csv")
X = datos.loc[:, list(features)]

predicciones = modelo.predict(X)

np.save(
    f"predicciones_v1_sklearn_{sklearn.__version__}.npy",
    predicciones
)

print("Version:", sklearn.__version__)
print("Predicciones:", len(predicciones))
print("Primeras 5:", predicciones[:5])
