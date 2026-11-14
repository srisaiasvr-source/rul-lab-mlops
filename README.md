# RUL Lab — Web local para tu artículo de turbinas

Esta aplicación local utiliza **Streamlit** para mostrar el modelo de **Random Forest** entrenado en Google Colab con NASA C-MAPSS FD001. Incluye: resumen histórico de la Fase 1, predicción RUL de motores, explicaciones SHAP y una primera simulación de drift.

> Importante: es un prototipo académico, NO un sistema validado para mantenimiento aeronáutico real. Los resultados históricos vienen del experimento que ejecutaste en Colab; la web solo hace predicciones nuevas cuando cargas los artefactos correctos.

## Paso 1. Preparar Python en Windows 11

Instala **Python 3.11 de 64 bits** desde `https://www.python.org/downloads/`. Activa la opción **Add python.exe to PATH** si aparece. Abre la consola (`Win + R` → `cmd`) y escribe `py --version`.

## Paso 2. Extraer esta carpeta

Descomprime el ZIP en tu computadora, por ejemplo:

`C:\RUL_Lab\`

Conserva intactos los nombres de los archivos.

## Paso 3. Copiar el modelo de Colab

Copia estos dos archivos desde la carpeta `Articulo_RUL` de tu Drive o descárgalos desde Colab:

- `modelo_rul_fd001_v1.pkl`
- `features_fd001_v1.pkl`

Pégalos en `C:\RUL_Lab\modelos\`. Si tu versión de Colab guardó otros nombres, renómbralos únicamente si corresponden a esos mismos artefactos.

**Seguridad:** `joblib`/`pickle` puede ejecutar código al cargar un archivo. Utiliza solamente tus propios `.pkl`, no modelos descargados de desconocidos.

**Compatibilidad:** el modelo suele necesitar una versión de scikit-learn compatible con aquella usada al entrenarlo. Si ves un error de deserialización, consulta en Colab `import sklearn; print(sklearn.__version__)` y utiliza esa versión dentro del entorno virtual local.

## Paso 4. Iniciar la web

En Windows, haz doble clic en **`iniciar_windows.bat`**. La primera vez se instala un entorno de Python y las librerías (requiere Internet). El navegador debe abrir:

**http://localhost:8501**

Si no se abre automáticamente, escribe la dirección en Chrome. No hace falta contratar servidor ni subir nada a Internet.

Para detener la web: vuelve a la consola y pulsa **Ctrl + C**.

## Paso 5. Cargar los datos NASA

En el menú de la izquierda de la web:

1. Carga **`test_FD001.txt`** (datos de 100 motores de prueba).
2. Opcionalmente carga **`RUL_FD001.txt`** para obtener valores reales y métricas. El archivo contiene el RUL al último ciclo observado de cada motor. La app reconstruye los valores a lo largo de la trayectoria y aplica el recorte de 125 ciclos usado en el modelo.
3. Para probar **Drift controlado**, carga **`X_train_reference.csv`** exportado desde Colab (instrucciones debajo).

Para el **test oficial**, la web calcula métricas en el **último ciclo de cada motor**. Esto no es lo mismo que las métricas que calculaste sobre todos los ciclos de los 20 motores de validación.

## Paso 6. Exportar la referencia desde Colab (para Drift)

En tu notebook donde todavía existen `X_train` y `features` ejecuta una celda nueva:

```python
X_train[features].to_csv('/content/X_train_reference.csv', index=False)
from google.colab import files
files.download('/content/X_train_reference.csv')
```

Este CSV representa las variables sobre las que se entrenó el modelo. Si reiniciaste Colab y perdiste esas variables, vuelve a ejecutar todas las celdas en orden antes de exportarlo.

## ¿Qué tiene la web?

- **Resumen:** tabla de los cuatro modelos y resultados verificados del Baseline V1 (solo lectura).
- **Predicción RUL:** evalúa el modelo cargado y muestra la curva de un motor. Con etiquetas RUL, calcula RMSE/MAE/R² y NASA Score para los 100 motores del test oficial.
- **Explicabilidad SHAP:** elige motor y ciclo y genera un gráfico waterfall desde el archivo de modelo real.
- **Drift controlado:** suma un sesgo artificial a un sensor y compara KS y Wasserstein entre referencia de entrenamiento y distribución modificada; con RUL real, mide RMSE antes/después.

## Alcances y límites

- El app no entrena un modelo desde cero ni sustituye Colab.
- Los resultados del baseline son los números históricos que ya obtuviste: RF RMSE 18.4331, MAE 13.5817, R² 0.8045.
- **Data Drift** es un cambio en la distribución de las entradas. No es equivalente a **Concept Drift**. Una perturbación de sensores no demuestra, por sí sola, cambio en la relación entre X e y.
- El modelo se entrenó con RUL recortado a 125. Esta aplicación usa el mismo recorte cuando compara con RUL real.
- El modelo aún no está certificado, el drift aquí es simulado y la arquitectura MLOps gobernada está pendiente.
