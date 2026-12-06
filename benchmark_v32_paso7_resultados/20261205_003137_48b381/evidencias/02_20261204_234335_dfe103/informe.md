# V3.2 — Paso 2: sensibilidad multicriterio

Pesos originales: Random Forest. Se evaluaron 1,771 combinaciones con paso 5 pp; 0 empates. Mayor cuota de escenarios: Regresión lineal (44.10%).

El cambio más cercano de ganador excluyendo al ganador base ocurre al trasladar 5 puntos porcentuales entre criterios (en esta cuadrícula), hacia XGBoost.

## Interpretación

Los costos min-max se calculan entre los cinco candidatos y los pesos suman 100%. Los empates reparten una unidad de victoria entre sus ganadores. La cuota de escenarios describe una cuadrícula de pesos, no una probabilidad de superioridad ni una distribución de preferencias operacionales. La distancia es la mitad de la suma de diferencias absolutas de pesos. No se reentrena ni se consulta el test oficial. Los resultados dependen de las métricas OOF fijas, del conjunto de candidatos, del paso y de los criterios escogidos. No se ajustarán pesos para favorecer un modelo ni se promoverá un candidato automáticamente.
