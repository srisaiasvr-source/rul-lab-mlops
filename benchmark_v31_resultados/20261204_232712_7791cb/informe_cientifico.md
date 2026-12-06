# RUL Lab V3.1 — Informe de evaluación complementaria

Ejecución: 20261204_232712_7791cb · 2026-12-05T04:29:41.360885+00:00

## Protocolo
GroupKFold de 5 particiones sobre 100 motores del archivo train. Todos los ciclos de un motor quedan en un único fold de validación. Las 17 variables se mantienen fijas según el proyecto; el aumento V2 y las desviaciones se calculan solo con datos del fold de entrenamiento. RUL y predicciones limitados a 0–125 ciclos. No se usa el test oficial para esta evaluación.

## Resultados

| Modelo | RMSE OOF | MAE | R² | NASA/fila | Sobreestimación >30 (%) | Degradación media positiva (%) | Costo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 18.7958 | 13.6960 | 0.7966 | 14.0648 | 7.60 | 3.92 | 38.71 |
| XGBoost | 18.6721 | 13.4940 | 0.7992 | 13.5149 | 7.86 | 3.08 | 39.48 |
| Gradient Boosting | 18.7667 | 13.6606 | 0.7972 | 13.2548 | 8.13 | 3.43 | 49.55 |
| Random Forest + aumento V2 | 19.2160 | 14.0805 | 0.7874 | 14.4028 | 7.85 | 4.41 | 57.62 |
| Regresión lineal | 20.9946 | 16.3105 | 0.7462 | 9.1810 | 8.21 | 1.08 | 60.00 |

## Justificación de selección
Con el criterio primario de RMSE OOF, el menor error corresponde a **XGBoost** (18.6721 ciclos). Con los pesos ilustrativos fijos del análisis multicriterio (40% RMSE, 30% NASA Score por fila, 20% tasa de sobreestimación superior a 30 ciclos y 10% degradación positiva media frente a drift), el menor costo corresponde a **Random Forest** (38.71/100). Random Forest con aumento V2 ocupa el puesto 4 y tiene RMSE 19.2160. Los dos criterios pueden producir recomendaciones distintas; no se cambia el modelo original.

## Comparación pareada de RMSE
| Comparador | RF V2 − comparador | IC 95% inferior | IC 95% superior |
|---|---:|---:|---:|
| Regresión lineal | -1.7786 | -2.4550 | -1.1140 |
| Random Forest | 0.4202 | 0.2677 | 0.5759 |
| Gradient Boosting | 0.4493 | 0.2477 | 0.6621 |
| XGBoost | 0.5439 | 0.3494 | 0.7479 |

## Limitaciones
Bootstrap pareado de 2000 remuestras de motores completos sobre predicciones fuera de muestra (OOF) fijas; no reentrena en cada remuestra ni incorpora toda la incertidumbre del ajuste. Intervalos percentiles individuales sin corrección por comparaciones múltiples: exploratorios. Métricas agregadas por fila (motores con más ciclos pesan más); NASA Score por fila se usa para facilitar comparaciones. Drift: perturbaciones sintéticas individuales, no fallas físicas. Los pesos y normalización min-max son decisiones analíticas propuestas después del estudio original, no umbrales certificados. Selección de variables original fija; no se rehace dentro de folds. Los resultados de FD001 ya eran conocidos: este análisis no es confirmación independiente ni valida seguridad operacional real. No se modifica el modelo V2 ni su evidencia histórica.
