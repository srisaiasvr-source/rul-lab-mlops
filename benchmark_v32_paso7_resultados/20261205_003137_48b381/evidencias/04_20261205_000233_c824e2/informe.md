# V3.2 Paso 4 — Aumento multisensor

Ejecución: 20261205_000233_c824e2 · V3.1: 20261204_232712_7791cb · Paso 3: 20261204_234746_f2328e.

## Protocolo
Seis candidatos RF, mismos folds externos. Configuración optimizada por fold recuperada exclusivamente de la búsqueda interna del paso 3. Aumento V2: +1 DE S9 y −1 DE S11 en dos copias separadas. Multisensor: dos copias simétricas con sesgos de ±0.25 o ±0.50 DE por motor y sensor, sin modificar etiquetas. Todas las estadísticas provienen del train del fold. Tres copias totales contando originales en todos los candidatos aumentados.

| Modelo | RMSE | NASA/fila | Sobreest. >30 % | Drift medio positivo % | RMSE máximo perturbado | S14 máximo | Costo |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF V3 multisensor 0.25 | 18.5602 | 13.8722 | 8.06 | 2.78 | 22.6402 | 19.8805 | 16.02 |
| RF optimizado | 18.6322 | 13.9378 | 7.77 | 3.68 | 25.0243 | 19.9968 | 20.92 |
| RF base | 18.7958 | 14.0648 | 7.60 | 3.92 | 25.8770 | 20.0076 | 34.71 |
| RF V3 multisensor 0.50 | 18.8834 | 13.8336 | 8.50 | 1.75 | 21.0665 | 20.3671 | 39.71 |
| RF optimizado + V2 | 18.8831 | 14.1412 | 8.02 | 4.10 | 28.7350 | 28.7350 | 54.11 |
| RF aumento V2 | 19.2160 | 14.4028 | 7.85 | 4.41 | 30.1869 | 30.1869 | 85.59 |

## Interpretación
Menor RMSE limpio: RF V3 multisensor 0.25. Menor peor RMSE individual: RF V3 multisensor 0.50. Menor costo entre estos seis candidatos: RF V3 multisensor 0.25. No se promueve automáticamente ningún modelo.

## Limitaciones
Análisis retrospectivo y exploratorio del mismo FD001, sin test oficial. Los candidatos de aumento se definen después de observar análisis anteriores, por tanto su ranking no es confirmación independiente. Bootstrap de 10000 remuestras por motor sobre OOF fijo; ajuste Bonferroni de cinco contrastes contra RF optimizado, sin incorporar toda la incertidumbre del reentrenamiento. Las perturbaciones son artificiales, no fallas mecánicas. Las etiquetas no cambian; la validez física del aumento no está demostrada. El estrés simultáneo es separado del ranking para mantener escenarios comparables con V3.1. El costo min-max se recalcula en este conjunto de seis candidatos y no se compara directamente con costos previos. No se genera ni reemplaza un modelo desplegable: cada fold entrena un modelo distinto.