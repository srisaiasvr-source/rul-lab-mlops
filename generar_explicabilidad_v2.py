
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
SALIDA = BASE / "evidencias_shap_v2"
SALIDA.mkdir(exist_ok=True)

SEED = 42
N_MUESTRA = 100
MOTOR = 50


# 1. Cargar modelo y variables V2
modelo = joblib.load(
    BASE / "modelos/modelo_rul_fd001_v2.pkl"
)

features = list(joblib.load(
    BASE / "modelos/features_fd001_v2.pkl"
))


# 2. Cargar datos oficiales de prueba
columnas = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test = pd.read_csv(
    BASE / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columnas
)

X = test[features].copy()

# Muestra reproducible para SHAP global
X_muestra = X.sample(
    n=min(N_MUESTRA, len(X)),
    random_state=SEED
)


# 3. Calcular valores SHAP
print("Calculando explicabilidad SHAP V2...")

explainer = shap.TreeExplainer(modelo)
valores_shap = explainer(X_muestra, check_additivity=False)


# 4. Importancia global
plt.figure()
shap.plots.bar(
    valores_shap,
    max_display=17,
    show=False
)

plt.tight_layout()
plt.savefig(
    SALIDA / "01_shap_bar_global_v2.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close("all")


# 5. Beeswarm global
plt.figure()
shap.plots.beeswarm(
    valores_shap,
    max_display=17,
    show=False
)

plt.tight_layout()
plt.savefig(
    SALIDA / "02_shap_beeswarm_global_v2.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close("all")


# 6. Explicación local del motor 50
datos_motor = test[
    test["unit"] == MOTOR
].sort_values("cycle")

if datos_motor.empty:
    raise ValueError(f"No se encontró el motor {MOTOR}")

fila_motor = datos_motor.iloc[[-1]]
X_motor = fila_motor[features]

explicacion_local = explainer(
    X_motor,
    check_additivity=False
)

prediccion = float(modelo.predict(X_motor)[0])
valor_base = float(
    np.asarray(explicacion_local.base_values).reshape(-1)[0]
)
suma_shap = float(
    np.asarray(explicacion_local.values).sum()
)

reconstruccion = valor_base + suma_shap
diferencia = abs(prediccion - reconstruccion)

shap.plots.waterfall(
    explicacion_local[0],
    max_display=17,
    show=False
)

plt.tight_layout()
plt.savefig(
    SALIDA / "03_shap_waterfall_motor50_v2.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close("all")


# 7. Evidencia JSON
evidencia = {
    "modelo": "RandomForest V2",
    "dataset": "NASA C-MAPSS FD001",
    "version_shap": shap.__version__,
    "muestra_global": len(X_muestra),
    "motor_explicado": MOTOR,
    "ciclo_explicado": int(fila_motor["cycle"].iloc[0]),
    "prediccion_rul": prediccion,
    "valor_base_shap": valor_base,
    "suma_valores_shap": suma_shap,
    "prediccion_reconstruida": reconstruccion,
    "diferencia_absoluta": diferencia,
    "reconstruccion_correcta": bool(diferencia < 1e-6),
    "variables": features,
    "graficos": [
        "01_shap_bar_global_v2.png",
        "02_shap_beeswarm_global_v2.png",
        "03_shap_waterfall_motor50_v2.png"
    ]
}

with open(
    BASE / "evidencia_explicabilidad_v2.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(evidencia, f, indent=4)


print("\n=== EXPLICABILIDAD SHAP V2 ===")
print("Motor:", MOTOR)
print("Ciclo:", evidencia["ciclo_explicado"])
print("Predicción RUL:", round(prediccion, 4))
print("Valor base:", round(valor_base, 4))
print("Suma SHAP:", round(suma_shap, 4))
print("Reconstrucción:", round(reconstruccion, 4))
print("Diferencia:", diferencia)
print("Reconstrucción correcta:", diferencia < 1e-6)
print("Gráficos guardados en:", SALIDA)
