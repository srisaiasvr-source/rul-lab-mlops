# Paso 5 — Fronteras de Pareto

Ejecución: 20261205_001158_2bc811. V3.1: 20261204_232712_7791cb. Paso 4: 20261205_000233_c824e2.

Todos los objetivos se minimizan. A domina a B si no es peor en ninguno y es estrictamente mejor en al menos uno. Se usan valores CSV sin redondear. No hay ponderaciones ni promoción automática.

| Alcance | Objetivos | Candidatos no dominados |
|---|---|---|
| rf | rmse, rmse_perturbado_max | RF V3 multisensor 0.25, RF V3 multisensor 0.50 |
| rf | rmse, nasa_score_por_fila, sobreestimacion_pct, rmse_perturbado_max | RF V3 multisensor 0.25, RF optimizado, RF base, RF V3 multisensor 0.50 |
| rf | rmse, nasa_score_por_fila, sobreestimacion_pct, drift_medio_positivo_pct | RF V3 multisensor 0.25, RF optimizado, RF base, RF V3 multisensor 0.50 |
| rf | rmse, simultaneo_rmse_max | RF V3 multisensor 0.25, RF optimizado + V2, RF V3 multisensor 0.50 |
| ampliado | rmse, rmse_perturbado_max | RF V3 multisensor 0.25, RF V3 multisensor 0.50 |
| ampliado | rmse, nasa_score_por_fila, sobreestimacion_pct, rmse_perturbado_max | RF V3 multisensor 0.25, RF optimizado, XGBoost, Gradient Boosting, RF base, RF V3 multisensor 0.50, Regresión lineal |
| ampliado | rmse, nasa_score_por_fila, sobreestimacion_pct, drift_medio_positivo_pct | RF V3 multisensor 0.25, RF optimizado, XGBoost, Gradient Boosting, RF base, RF V3 multisensor 0.50, Regresión lineal |

## Limitaciones
La comparación ampliada integra seis RF del paso 4 y tres algoritmos base de V3.1 con escenarios individuales y controles coincidentes. No incluye XGBoost ni Gradient Boosting optimizados del paso 3: todavía no disponen de drift comparable. El estrés simultáneo solo se compara entre los seis RF. No se mezclan costos min-max de distintos conjuntos. Dominancia puntual no equivale a diferencia estadística concluyente. OOF retrospectivo de FD001; los escenarios son artificiales. No se usa el test oficial, no se entrena ni se publica ningún modelo.