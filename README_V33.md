# RUL Lab V3.3

Prototipo academico de mantenimiento predictivo explicable sobre NASA C-MAPSS FD001.

- Python 3.11. Entrada: `rul_lab_v33.py`. Dependencias directas fijadas en `requirements.txt` a las versiones documentadas localmente.
- Instalar: `python -m pip install -r requirements.txt`. Ejecutar: `python -m streamlit run rul_lab_v33.py`.
- Las evidencias publicas son copias documentales derivadas; ver `LEEME_EVIDENCIAS_PUBLICAS.md` y `procedencia_publica_v33.json`.
- La copia documental de la replica no es un entorno de entrenamiento reanudable. Para repetir el entrenamiento, usar una carpeta nueva con `reproducir_desde_cero.py --preparar --workspace nueva_replica` y luego `reproducir_desde_cero.py --ejecutar --workspace nueva_replica --hasta 7 --historico`.
- MLflow local no es accesible desde Streamlit Cloud; los hashes del expediente publico difieren de los originales registrados.
- El test historico y la validacion cruzada se reportan por separado. No se autoriza promocion ni se afirma seguridad operacional.
