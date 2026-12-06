"""CRISP-DM documental: no entrena, no altera el expediente ni registra ejecuciones."""
from pathlib import Path
import pandas as pd
import streamlit as st
from rul_v33_data import ROOT, REQUIRED, runs, load_expediente, load_benchmark, readj, sha

BASE = Path(__file__).resolve().parent
PHASES = [
    ('01 · Comprensión del negocio','Entender','Anticipar la vida útil restante de motores turbofán simulados y evaluar el riesgo de sobreestimarla.','Objetivo: estimar RUL y estudiar precisión, explicabilidad y robustez.','No constituye una aplicación de mantenimiento aeronáutico certificada.'),
    ('02 · Comprensión de los datos','Analizar','Examinar NASA C-MAPSS FD001: identificadores, ciclos, condiciones operativas y sensores.','Identificar las fuentes de desarrollo y prueba y entender la etiqueta RUL.','Los datos son simulados; el test oficial se mantiene separado del desarrollo.'),
    ('03 · Preparación de los datos','Preparar','Calcular RUL a partir de las trayectorias completas de desarrollo, limitarlo a 125 ciclos y reutilizar las variables del modelo original.','Separar motores completos; no mezclar ciclos del mismo motor entre entrenamiento y validación.','Las variables originales permanecen fijas; su selección no se repite dentro de los folds.'),
    ('04 · Modelado','Entrenar','Comparar regresión lineal, Random Forest, Gradient Boosting y XGBoost, además de RF con aumento V2.','Comparación de candidatos, optimización agrupada y aumento multisensor experimental.','Los candidatos V3 no sustituyen los modelos publicados.'),
    ('05 · Evaluación','Evaluar','Medir RMSE, MAE, R² y penalización NASA; estudiar SHAP, drift, curvas de aprendizaje e incertidumbre.','Separar resultados OOF de los resultados históricos del último ciclo del test oficial.','ROC/AUC corresponde a clasificación derivada de riesgo; SHAP no prueba causalidad física.'),
    ('06 · Despliegue','Publicar','Integrar el prototipo Streamlit, trazabilidad documental y seguimiento de experimentos con MLflow.','Gobernanza, verificación de evidencias y decisión de promoción.','No hay promoción automática ni conexión a motores reales. Registro MLflow requiere verificación aparte.'),
]

def source_manifest(path, meta, i):
    o = next(x for x in meta['origenes'] if int(x['etapa']) == i)
    name = o['id']
    if Path(name).name != name or name in ('.','..'):
        raise ValueError('Identificador de etapa inválido.')
    rel = f'evidencias/{i:02d}_{name}/manifiesto.json'
    p = (Path(path)/rel).resolve()
    if not p.is_relative_to(Path(path).resolve()):
        raise ValueError('Ruta fuera del expediente.')
    inv = pd.read_csv(Path(path)/'inventario_sha256.csv')
    row = inv[inv.archivo.eq(rel)]
    if len(row)!=1 or not p.is_file() or sha(p)!=o['sha256_manifiesto'] or sha(p)!=str(row.iloc[0].sha256) or p.stat().st_size!=int(row.iloc[0].bytes):
        raise ValueError('Manifiesto de origen no verificado.')
    return readj(p)

def partition_table(m):
    parts=m['particiones']; val=[]; rows=[]
    universe=set().union(*(set(x['motores_train'])|set(x['motores_val']) for x in parts))
    for x in parts:
        tr=list(x['motores_train']); va=list(x['motores_val']); overlap=set(tr)&set(va)
        if overlap or len(set(tr))!=len(tr) or len(set(va))!=len(va) or set(tr)|set(va)!=universe:
            raise ValueError('Partición inválida o con fuga por identificador de motor.')
        val.extend(va); rows.append({'Fold':x['fold'],'Entrenamiento':len(tr),'Validación':len(va),'Motores compartidos':len(overlap)})
    if len(parts)!=int(m['folds']) or len(val)!=len(set(val)) or set(val)!=universe or len(universe)!=int(m['motores']):
        raise ValueError('Cobertura de motores inconsistente.')
    return pd.DataFrame(rows)

def summary(meta,t,cv):
    best=t['cv'].loc[t['cv'].rmse.idxmin()]; multi=t['multisensor'].loc[t['multisensor'].rmse.idxmin()]
    return (f"Expediente: {meta['id']}\n\n"
        f"CRISP-DM organiza el trabajo en seis fases: comprender el problema, analizar los datos, prepararlos, modelar, evaluar y desplegar. "
        f"En RUL Lab usamos {cv['motores']} motores de desarrollo, {len(cv['features'])} variables y {cv['folds']} particiones agrupadas por motor. "
        f"En la evaluación V3.1, {best.modelo} obtuvo el menor RMSE OOF ({best.rmse:.4f} ciclos). "
        f"Entre las variantes multisensor evaluadas, {multi.modelo} obtuvo {multi.rmse:.4f} ciclos. "
        f"La gobernanza registró {meta['elegibles']} elegibles y {meta['bloqueados']} bloqueados; no autorizó promoción. "
        "Streamlit permite interactuar con el prototipo y MLflow registra experimentos cuando el servicio está disponible. "
        "Estos resultados retrospectivos no prueban seguridad operacional ni validación independiente.\n")

def table(df):
    st.dataframe(df,hide_index=True,use_container_width=True)

def metrics(items):
    for c,(label,value) in zip(st.columns(len(items)),items): c.metric(label,value)

def render_crisp_dm():
    st.markdown('''<div style="background:linear-gradient(115deg,#0b1830,#174376);color:#fff;border-radius:18px;padding:24px 30px;margin-bottom:18px"><div style="color:#a8c9f4;font-size:12px;letter-spacing:.14em">RUL LAB / METODOLOGÍA / V3.3</div><h1 style="color:white;margin:6px 0">CRISP-DM · de la investigación a la evidencia</h1><p style="color:#d2e4fb;margin:0">Seis fases iterativas · Desarrollo, evaluación y despliegue experimental</p></div>''',unsafe_allow_html=True)
    st.caption('Mapa documental de las actividades realizadas. CRISP-DM organiza el proceso; MLOps aporta herramientas y prácticas de gestión y trazabilidad.')
    candidates=runs(BASE,ROOT,REQUIRED)
    meta=t=cv=None
    if candidates:
        chosen=st.selectbox('Expediente V3.2',candidates,format_func=lambda p:p.name,key='crisp_v33_exp')
        try:
            meta,t,_=load_expediente(chosen); cv=source_manifest(chosen,meta,0); partitions=partition_table(cv)
        except Exception as e:
            st.error(f'No se puede acreditar la evidencia seleccionada: {e}'); meta=t=cv=None
    else: st.info('No hay expediente consolidado. Se muestra solo la explicación metodológica.')
    idx=st.radio('Explorar fase',range(6),format_func=lambda i:PHASES[i][0],horizontal=True,key='crisp_v33_phase')
    title,keyword,activity,evidence,lim=PHASES[idx]
    st.subheader(title); st.caption(f'Palabra clave: {keyword}')
    a,b=st.columns(2)
    with a: st.markdown('**¿Qué hicimos?**'); st.write(activity)
    with b: st.markdown('**¿Qué buscamos demostrar?**'); st.write(evidence)
    st.info(lim)
    if idx==0:
        st.markdown('**Pregunta central:** ¿cuántos ciclos de vida útil quedan y qué tan confiable es la estimación ante cambios en los datos?')
        st.markdown('**Criterios:** RMSE y MAE para error, NASA Score para penalizar especialmente sobreestimaciones, drift para cambios de distribución y gobernanza para evitar promoción sin controles.')
    if cv is not None:
        st.markdown('### Evidencias del expediente seleccionado')
        if idx==1:
            metrics([('Motores de desarrollo',cv['motores']),('Registros de desarrollo',f"{cv['filas']:,}"),('Columnas originales',26),('Variables del modelo',len(cv['features']))])
            table(pd.DataFrame({'Archivo':['train_FD001.txt','test_FD001.txt','RUL_FD001.txt'],'Función':['Trayectorias de desarrollo hasta fin de vida simulado','Trayectorias truncadas para prueba oficial','Vida restante verdadera al último ciclo de cada motor de test']}))
            st.code(cv['sha256_train'],language=None); st.caption('SHA-256 de train registrado en el manifiesto de V3.1.')
            if st.button('Cotejar train local con manifiesto',key='crisp_v33_hash'):
                p=BASE/'train_FD001.txt'
                if not p.is_file(): st.warning('No está disponible el archivo train local.')
                elif sha(p)==cv['sha256_train']: st.success('El hash local coincide.')
                else: st.error('El hash local no coincide con la fuente registrada.')
        elif idx==2:
            metrics([('Variables',len(cv['features'])),('Límite RUL',cv['rul_max']),('Semilla',cv['seed']),('Folds',cv['folds'])])
            st.latex(r'RUL_{i,t}=\min(125,\max(t_i)-t)')
            with st.expander('Variables seleccionadas',expanded=True): st.write(', '.join(cv['features']))
            table(partitions); st.caption('Cotejo de listas de motores del manifiesto; cada motor aparece una vez en validación.')
            st.markdown('**V3.0:** división inicial 80/20. **V3.1:** validación agrupada sobre los 100 motores de desarrollo.')
        elif idx==3:
            table(t['cv'][['modelo','rmse','mae','r2','costo_multicriterio']]); st.markdown('**Optimización anidada**'); table(t['optimization']); st.markdown('**Aumento multisensor**'); table(t['multisensor'][['modelo','rmse','rmse_perturbado_max','sobreestimacion_pct']])
            with st.expander('Configuraciones registradas V3.1'): st.json(cv['parametros'])
        elif idx==4:
            st.markdown('**Desarrollo: predicciones fuera de muestra (OOF)**'); table(t['cv'][['modelo','rmse','mae','r2','nasa_score_por_fila']]); st.markdown('**Comparaciones pareadas**'); table(t['pairs'][['modelo_A','modelo_B','diferencia_A_menos_B','ic_bonf_inf','ic_bonf_sup','resultado_ajustado']]); st.markdown('**Robustez**'); table(t['multisensor'][['modelo','rmse_perturbado_max','simultaneo_rmse_max']]); st.caption('Consulta Benchmark y curvas, y Predicción · SHAP · Drift, en el menú lateral para ver los gráficos y explicaciones.')
            bm=runs(BASE,'benchmark_resultados',['manifiesto.json','metricas.csv'])
            if bm:
                source=st.selectbox('Test histórico (fuente separada)',bm,format_func=lambda p:p.name,key='crisp_v33_test')
                try:
                    _,q=load_benchmark(source); st.markdown('**Test histórico: último ciclo de 100 motores**'); table(q[['modelo','rmse','mae','r2','nasa_score']]); st.caption('NASA Score total del test no es comparable directamente con NASA Score por fila OOF. No se usó el test para decidir candidatos V3.2.')
                except Exception as e: st.warning(f'Benchmark no legible: {e}')
        elif idx==5:
            metrics([('Elegibles',meta['elegibles']),('Bloqueados',meta['bloqueados']),('Promoción','NO')]); table(t['decisions'][['modelo','decision','criterios_cumplidos','motivos']]); st.caption('Fuente: expediente local verificado; no confirma registro en MLflow.')
            st.code('python consolidar_v32.py --register-only "'+str(chosen.relative_to(BASE))+'"',language='bash'); st.caption('Ejecutar solo con MLflow activo. Registra el expediente existente sin reentrenar.')
        st.divider()
        with st.expander('Guion breve para sustentación'):
            script=summary(meta,t,cv); st.write(script); st.download_button('Descargar guion TXT',script,file_name='CRISP_DM_RUL_Lab.txt',mime='text/plain')
    st.markdown('### El proceso es iterativo')
    st.write('Si la evaluación identifica errores o drift, se puede regresar a preparación o modelado. Si un candidato incumple las reglas, se conserva el modelo publicado y se documenta la decisión.')
    st.caption('V3.3 · Mapa metodológico retrospectivo · No se modifican resultados ni modelos.')
