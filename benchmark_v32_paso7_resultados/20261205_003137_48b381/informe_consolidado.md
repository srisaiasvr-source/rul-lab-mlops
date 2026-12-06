# RUL Lab V3.2 — Expediente científico consolidado

Ejecución: 20261205_003137_48b381 · Origen V3.1: 20261204_232712_7791cb

## Decisión de cierre
**0 elegibles para revisión; 5 bloqueados; referencia RF base.** Ninguna promoción autorizada. No se modifica el modelo publicado.

| modelo | decision | criterios_cumplidos | motivos |
|---|---|---|---|
| RF V3 multisensor 0.25 | BLOQUEADO_POR_REGLAS | 4.0000 | Sobreestimaciones >30 ciclos (%) |
| RF optimizado | BLOQUEADO_POR_REGLAS | 3.0000 | Sobreestimaciones >30 ciclos (%); Peor RMSE individual |
| RF base | REFERENCIA | — | Referencia, no se evalúa para promoción |
| RF V3 multisensor 0.50 | BLOQUEADO_POR_REGLAS | 3.0000 | RMSE limpio; Sobreestimaciones >30 ciclos (%) |
| RF optimizado + V2 | BLOQUEADO_POR_REGLAS | 1.0000 | RMSE limpio; NASA Score por fila; Sobreestimaciones >30 ciclos (%); Peor RMSE individual |
| RF aumento V2 | BLOQUEADO_POR_REGLAS | 1.0000 | RMSE limpio; NASA Score por fila; Sobreestimaciones >30 ciclos (%); Peor RMSE individual |

## 1. Validación cruzada y selección

| modelo | rmse | mae | r2 | costo_multicriterio |
|---|---|---|---|---|
| Random Forest | 18.7958 | 13.6960 | 0.7966 | 38.7138 |
| XGBoost | 18.6721 | 13.4940 | 0.7992 | 39.4801 |
| Gradient Boosting | 18.7667 | 13.6606 | 0.7972 | 49.5514 |
| Random Forest + aumento V2 | 19.2160 | 14.0805 | 0.7874 | 57.6214 |
| Regresión lineal | 20.9946 | 16.3105 | 0.7462 | 60.0000 |

## 2. Comparación pareada RF / XGBoost

| modelo_A | modelo_B | diferencia_A_menos_B | ic95_inf | ic95_sup | ic_bonf_inf | ic_bonf_sup | resultado_ajustado |
|---|---|---|---|---|---|---|---|
| Random Forest | XGBoost | 0.1237 | 0.0159 | 0.2333 | -0.0309 | 0.2791 | No concluyente |

## 3. Sensibilidad de pesos

| modelo | victorias_unicas | cuota_fraccionaria_pct |
|---|---|---|
| Regresión lineal | 781 | 44.0994 |
| Random Forest | 652 | 36.8154 |
| XGBoost | 334 | 18.8594 |
| Gradient Boosting | 4 | 0.2259 |
| Random Forest + aumento V2 | 0 | 0.0000 |

Las cuotas describen combinaciones de pesos; no son probabilidades de superioridad.

## 4. Optimización anidada

| modelo | rmse_base | rmse_optimizado | ic_bonf_inf | ic_bonf_sup | resultado_ajustado |
|---|---|---|---|---|---|
| Random Forest | 18.7958 | 18.6322 | -0.2712 | -0.0665 | Mejora observada |
| Gradient Boosting | 18.7667 | 18.6266 | -0.2197 | -0.0573 | Mejora observada |
| XGBoost | 18.6721 | 18.5878 | -0.1238 | -0.0453 | Mejora observada |

## 5. Aumento multisensor

| modelo | rmse | sobreestimacion_pct | rmse_perturbado_max | simultaneo_rmse_max | costo_multicriterio |
|---|---|---|---|---|---|
| RF V3 multisensor 0.25 | 18.5602 | 8.0558 | 22.6402 | 35.4400 | 16.0208 |
| RF optimizado | 18.6322 | 7.7699 | 25.0243 | 38.6902 | 20.9186 |
| RF base | 18.7958 | 7.6002 | 25.8770 | 38.8443 | 34.7104 |
| RF V3 multisensor 0.50 | 18.8834 | 8.5018 | 21.0665 | 28.3295 | 39.7122 |
| RF optimizado + V2 | 18.8831 | 8.0219 | 28.7350 | 33.1941 | 54.1133 |
| RF aumento V2 | 19.2160 | 7.8523 | 30.1869 | 34.5852 | 85.5914 |

## 6. Pareto

| alcance | analisis | frontera |
|---|---|---|
| rf | precision_robustez | RF V3 multisensor 0.25, RF V3 multisensor 0.50 |
| rf | precision_riesgo_robustez | RF V3 multisensor 0.25, RF optimizado, RF base, RF V3 multisensor 0.50 |
| rf | criterios_v31 | RF V3 multisensor 0.25, RF optimizado, RF base, RF V3 multisensor 0.50 |
| rf | estres_simultaneo | RF V3 multisensor 0.25, RF optimizado + V2, RF V3 multisensor 0.50 |
| ampliado | precision_robustez | RF V3 multisensor 0.25, RF V3 multisensor 0.50 |
| ampliado | precision_riesgo_robustez | RF V3 multisensor 0.25, RF optimizado, XGBoost, Gradient Boosting, RF base, RF V3 multisensor 0.50, Regresión lineal |
| ampliado | criterios_v31 | RF V3 multisensor 0.25, RF optimizado, XGBoost, Gradient Boosting, RF base, RF V3 multisensor 0.50, Regresión lineal |

## 7. Gobernanza y próximos requisitos

- Validación independiente con criterios fijados antes de evaluarla
- Revisión humana de riesgo y umbrales
- Entrenamiento final y versionado del modelo candidato
- Verificación de reproducibilidad, SHAP y monitoreo del modelo final

## Limitaciones metodológicas
Los análisis son complementarios y retrospectivos sobre FD001. Los intervalos bootstrap sobre predicciones OOF fijas no capturan toda la incertidumbre del reentrenamiento. La búsqueda de hiperparámetros es limitada. Los pesos y reglas son exploratorios, no estándares aeronáuticos. Las perturbaciones son artificiales; no demuestran seguridad operacional. No se consultó el test oficial en estas etapas, pero el proyecto ya conoce sus resultados. Se requiere evaluación independiente con criterios fijados previamente. Los modelos V1/V2 publicados se mantienen intactos.

## Procedencia

| etapa | id | sha256_manifiesto |
|---|---|---|
| 0 | 20261204_232712_7791cb | cab6c1d635068855f158158b27e27c1123246073c0aabb988b1f540da3e8547f |
| 1 | 20261204_234028_cadc24 | db8dabb6f4f9809116c1dea41c5a713abfb3f86b61647b96f5b9b66bdf6be94a |
| 2 | 20261204_234335_dfe103 | b668c7650aa62583cc319fdade9f05e6fb8625269fec008b85a14d44b0eecba9 |
| 3 | 20261204_234746_f2328e | c7dfa929c4ff4ab4c56ce67d93df6dfef49aa86d6fa2853edcf8babbbb0f72d9 |
| 4 | 20261205_000233_c824e2 | 489c01f52e196664ade87db7c73eb7383d1433195e7a367d9b789715bdc896f8 |
| 5 | 20261205_001158_2bc811 | c1cdd1fdf88cda6ce63a9d4b0ce1f1705fa6d74aed0d4e1607e9a32cc4ad44fb |
| 6 | 20261205_001643_b2bd8f | 5cad1f6924fb0756064207727dedca1d93967581d483d96dbe14b89bf3c82034 |