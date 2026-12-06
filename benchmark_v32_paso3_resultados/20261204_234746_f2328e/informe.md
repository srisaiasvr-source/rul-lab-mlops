# V3.2 Paso 3 — Optimización anidada

Ejecución: 20261204_234746_f2328e; origen V3.1: 20261204_232712_7791cb.

**Protocolo:** 5 folds externos originales por motor, 3 internos por motor; cuatro configuraciones por familia (incluida base). Selección por RMSE interno agrupado por filas, desempate MAE y orden fijo. Evaluación externa OOF sin test oficial.

| Modelo | RMSE base | RMSE optimizado | Delta | IC ajustado | Resultado |
|---|---:|---:|---:|---|---|
| Random Forest | 18.7958 | 18.6322 | -0.1636 | [-0.2712, -0.0665] | Mejora observada |
| Gradient Boosting | 18.7667 | 18.6266 | -0.1401 | [-0.2197, -0.0573] | Mejora observada |
| XGBoost | 18.6721 | 18.5878 | -0.0843 | [-0.1238, -0.0453] | Mejora observada |

**Interpretación:** delta negativo favorece optimización. No se promociona automáticamente ningún modelo. Las configuraciones seleccionadas pueden variar por fold; no equivalen a un único modelo final entrenado.

**Limitaciones:** búsqueda pequeña, no exhaustiva. Bootstrap pareado de 10000 remuestras por motor sobre predicciones externas fijas, con corrección aproximada de Bonferroni para tres contrastes (IC 98.33% individuales); no incluye toda la incertidumbre del reentrenamiento. Variables originales fijas, sin repetir su selección. Evaluación retrospectiva del mismo FD001, no confirmación independiente. No se evalúa aumento de datos V2 en esta etapa ni seguridad operacional.