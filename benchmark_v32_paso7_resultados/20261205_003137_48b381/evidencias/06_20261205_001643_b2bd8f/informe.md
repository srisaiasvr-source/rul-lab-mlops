# Paso 6 — Gobernanza experimental

Ejecución: 20261205_001643_b2bd8f. Referencia: RF base.
Política exploratoria propuesta después de observar FD001; no es certificación ni criterio confirmatorio.

| Modelo | Decisión | Motivos |
|---|---|---|
| RF V3 multisensor 0.25 | BLOQUEADO_POR_REGLAS | Sobreestimaciones >30 ciclos (%) |
| RF optimizado | BLOQUEADO_POR_REGLAS | Sobreestimaciones >30 ciclos (%); Peor RMSE individual |
| RF base | REFERENCIA | Referencia, no se evalúa para promoción |
| RF V3 multisensor 0.50 | BLOQUEADO_POR_REGLAS | RMSE limpio; Sobreestimaciones >30 ciclos (%) |
| RF optimizado + V2 | BLOQUEADO_POR_REGLAS | RMSE limpio; NASA Score por fila; Sobreestimaciones >30 ciclos (%); Peor RMSE individual |
| RF aumento V2 | BLOQUEADO_POR_REGLAS | RMSE limpio; NASA Score por fila; Sobreestimaciones >30 ciclos (%); Peor RMSE individual |

## Alcance
Las reglas comparan estimaciones puntuales OOF bajo el mismo protocolo; no constituyen prueba de no inferioridad. Los intervalos adjuntos son frente a RF optimizado, no frente a RF base. No se modifica ningún modelo, alias ni registro de producción. Una decisión elegible solo permite revisión.

## Pendientes de promoción
- Validación independiente con criterios fijados antes de evaluarla
- Revisión humana de riesgo y umbrales
- Entrenamiento final y versionado del modelo candidato
- Verificación de reproducibilidad, SHAP y monitoreo del modelo final