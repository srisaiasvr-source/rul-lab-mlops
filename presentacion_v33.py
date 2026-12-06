"""Modo sustentación de 15 minutos. Consulta documental, sin entrenamiento."""
from pathlib import Path
import streamlit as st
import pandas as pd
from rul_v33_data import ROOT, REQUIRED, runs, load_expediente, load_benchmark, sha
BASE=Path(__file__).resolve().parent
# Tiempos en segundos; 11 estaciones, 900 segundos en total.
SLIDES=[
('Portada',45,'RUL · turbofán · arquitectura reproducible','Presentamos una arquitectura experimental para estimar la vida útil restante de motores turbofán simulados, explicar las predicciones y controlar el proceso de evaluación.','Diseño e implementación de una arquitectura reproducible para mantenimiento predictivo explicable de motores turbofán: modelos de ensamble, SHAP y monitoreo de drift.'),
('Problemática',75,'desgaste · anticipación · sobreestimación','El problema no es solo estimar cuántos ciclos quedan. Sobreestimar la vida restante puede retrasar una intervención. Por eso estudiamos el error, su dirección y el comportamiento ante cambios en los sensores.','¿Cuántos ciclos quedan y qué tan confiable es esa estimación?'),
('Brecha y objetivo',75,'predicción · explicación · trazabilidad','Nuestro aporte consiste en integrar la predicción RUL con explicabilidad, reproducibilidad y evaluación de cambios en los datos. El objetivo es diseñar e implementar una arquitectura experimental que permita comparar y gestionar estos modelos. No afirmamos que los algoritmos por sí solos sean nuevos.','Integrar predicción, explicabilidad y gestión del modelo en un flujo experimental.'),
('Fundamentos y metodología',60,'CRISP-DM · seis fases · iteración','CRISP-DM organizó las seis fases del trabajo: comprensión del negocio, comprensión y preparación de datos, modelado, evaluación y despliegue. MLOps complementa la metodología con prácticas de trazabilidad y gestión.','CRISP-DM organiza la investigación; MLOps gestiona sus evidencias.'),
('Datos y protocolo',90,'FD001 · 17 variables · 80/20 · GroupKFold','Utilizamos datos simulados de NASA C-MAPSS FD001. La partición original separó motores, no filas. La ampliación retrospectiva usa cinco particiones agrupadas por motor. El test oficial contiene otros cien motores; no se usa para optimizar los candidatos V3.2.','Separar motores completos evita compartir ciclos del mismo motor entre entrenamiento y validación.'),
('Modelado y arquitectura',75,'Random Forest · ensambles · Streamlit · MLflow','El flujo prepara los datos, entrena modelos, evalúa su desempeño y registra evidencias. Random Forest V2 usa 200 árboles y aumento de datos. Streamlit permite interactuar con el prototipo, mientras MLflow registra métricas, parámetros y artefactos.','Datos → modelos → evaluación → SHAP / drift → registro y consulta.'),
('Selección del algoritmo',100,'RMSE OOF · multicriterio · Bonferroni','XGBoost obtuvo el menor RMSE en V3.1. Random Forest obtuvo el menor costo con los pesos exploratorios originales. La comparación pareada ajustada permite examinar si la diferencia es concluyente; no confundimos ausencia de evidencia con equivalencia.','Comparación justa de candidatos y criterios explícitos.'),
('Resultados históricos del test',95,'RMSE · MAE · R² · NASA Score','La prueba oficial usa el último ciclo de cada uno de los cien motores y RUL limitado a 125 según el protocolo del proyecto. RMSE penaliza errores grandes, MAE mide error absoluto medio, R² mide ajuste y NASA Score penaliza más las sobreestimaciones. Estos resultados son históricos y no seleccionan el ganador de V3.2.','Test oficial histórico: evaluación separada de la validación OOF.'),
('Explicabilidad SHAP',90,'global · local · contribución','SHAP ayuda a identificar las variables que más influyen en las predicciones globales y a explicar un motor específico. Las contribuciones explican el comportamiento del modelo, no prueban causas físicas del deterioro.','Explicar por qué el modelo produjo una estimación.'),
('Drift y robustez',105,'KS · perturbaciones · multisensor · Pareto','KS cuantifica diferencias entre distribuciones; no demuestra por sí mismo una falla mecánica. Evaluamos perturbaciones artificiales y el efecto sobre el RMSE. La frontera de Pareto muestra compromisos entre precisión y robustez; no garantiza seguridad operacional.','Evaluar el modelo también cuando cambian las mediciones.'),
('Resultados de gobernanza',90,'reglas · bloqueos · evidencia · MLflow','Los candidatos deben cumplir reglas experimentales, no solo mejorar RMSE. El expediente conserva decisiones y procedencia verificable. Si un candidato incumple un criterio, no se autoriza promoción. La evaluación es retrospectiva y requiere validación independiente antes de cualquier aplicación real.','Cierre de resultados: trazabilidad y decisiones documentadas, sin promoción automática.')]
assert sum(x[1] for x in SLIDES)==900

def clock(s): return f'{s//60:02d}:{s%60:02d}'
def evidence_image(path, stage, filename):
    """Solo muestra un gráfico incluido en el inventario y con hash coincidente."""
    if path is None: return None
    inv=pd.read_csv(path/'inventario_sha256.csv',dtype={'archivo':str,'sha256':str})
    prefix=f'evidencias/{stage:02d}_'
    rows=inv[inv.archivo.str.startswith(prefix)&inv.archivo.str.endswith('/'+filename)]
    if len(rows)!=1: return None
    r=rows.iloc[0]; p=(path/r.archivo).resolve()
    if not p.is_relative_to(path.resolve()) or not p.is_file() or p.stat().st_size!=int(r.bytes) or sha(p)!=r.sha256: return None
    return p

def show_table(df,cols):
    st.dataframe(df[cols],hide_index=True,use_container_width=True)

def show_chart(path,caption):
    if path and path.is_file(): st.image(str(path),caption=caption,use_container_width=True)
    else: st.caption('Gráfico no disponible en la fuente seleccionada.')

def render_presentacion():
    st.markdown('''<div style="background:linear-gradient(115deg,#0b1830,#174376);color:white;border-radius:16px;padding:25px 30px;margin-bottom:14px"><small style="letter-spacing:.15em;color:#b8d4fa">RUL LAB / SUSTENTACIÓN / V3.3</small><h1 style="color:white;margin:.4em 0">Presentación científica · 15 minutos</h1><div style="color:#d2e4fb">Recorrido guiado · Evidencias existentes · Hasta resultados</div></div>''',unsafe_allow_html=True)
    a,b=st.columns(2); ex=runs(BASE,ROOT,REQUIRED); bm=runs(BASE,'benchmark_resultados',['manifiesto.json','metricas.csv'])
    ep=a.selectbox('Expediente V3.2',ex,format_func=lambda p:p.name,key='present_exp') if ex else None
    bp=b.selectbox('Test histórico (fuente separada)',bm,format_func=lambda p:p.name,key='present_bm') if bm else None
    m=t=q=None
    if ep:
        try: m,t,_=load_expediente(ep)
        except Exception as e: st.error(f'Expediente no acreditado: {e}'); ep=None
    else: st.info('No hay expediente consolidado local. Las secciones metodológicas siguen disponibles.')
    if bp:
        try: _,q=load_benchmark(bp)
        except Exception as e: st.warning(f'Benchmark no disponible: {e}'); bp=None
    else: st.info('No hay benchmark histórico local.')
    if 'present_index' not in st.session_state: st.session_state.present_index=0
    def move(step): st.session_state.present_index=max(0,min(len(SLIDES)-1,st.session_state.present_index+step))
    idx=st.selectbox('Sección',list(range(len(SLIDES))),format_func=lambda i:f'{i+1:02d} · {SLIDES[i][0]}',key='present_index')
    title,sec,keywords,notes,headline=SLIDES[idx]; elapsed=sum(x[1] for x in SLIDES[:idx]); end=elapsed+sec
    st.progress(end/900,text=f'Sección {idx+1}/{len(SLIDES)} · Plan de exposición {clock(elapsed)}–{clock(end)} / 15:00 (no es cronómetro)')
    l,c,r=st.columns([1,2,1]); l.button('← Anterior',disabled=idx==0,on_click=move,args=(-1,),key='present_prev'); c.caption(f'Tiempo sugerido: {clock(sec)}'); r.button('Siguiente →',disabled=idx==len(SLIDES)-1,on_click=move,args=(1,),key='present_next')
    st.header(f'{idx+1:02d} / {title}'); st.subheader(headline); st.caption('Palabras clave: '+keywords)
    if idx==1:
        st.info('Ejemplo conceptual: si quedan 20 ciclos y se predicen 40, el error es +20 ciclos. No es un dato de un motor real.')
    elif idx==2:
        st.write('Aporte de integración: predicción RUL + SHAP + drift + reproducibilidad + gobernanza. La brecha bibliográfica y sus referencias deben presentarse desde el artículo, no se reconstruyen automáticamente.')
    elif idx==3:
        st.markdown('**Entender → Analizar → Preparar → Entrenar → Evaluar → Publicar**'); st.caption('Proceso iterativo: evaluación puede devolvernos a preparación o modelado.')
    elif idx==4:
        if ep:
            try:
                origin=next(x for x in m['origenes'] if int(x['etapa'])==0)
                from rul_v33_data import readj
                p=ep/'evidencias'/f"00_{origin['id']}"/'manifiesto.json'
                if sha(p)!=origin['sha256_manifiesto']: raise ValueError('Manifiesto de origen alterado')
                data=readj(p); features=data['features']; st.write(f'Variables del expediente: {len(features)}'); st.write(', '.join(features)); st.write(f"Semilla: {data['seed']} · Particiones externas: {len(data['particiones'])}")
            except Exception as e: st.warning(f'No se pudo leer el protocolo: {e}')
        st.write('Protocolo inicial: 80 motores para entrenamiento, 20 para validación y 100 motores distintos en el test oficial. La evaluación V3.1 utiliza cinco folds sobre los motores de desarrollo.')
    elif idx==5:
        st.write('Random Forest · Gradient Boosting · XGBoost · Regresión lineal'); st.write('V2: 200 árboles, mínimo 2 muestras por hoja, semilla 42. V3.2: candidatos experimentales, no promovidos.'); st.info('MLflow es un registro de experimentos y artefactos, no una certificación ni una prueba de entrenamiento automático.')
    elif idx==6 and t is not None:
        cv=t['cv']; show_table(cv.sort_values('rmse'),['modelo','rmse','mae','r2','costo_multicriterio']); a=cv.loc[cv.rmse.idxmin()]; b=cv.loc[cv.costo_multicriterio.idxmin()]; st.write(f'Menor RMSE OOF: **{a.modelo} ({a.rmse:.4f})**. Menor costo exploratorio: **{b.modelo} ({b.costo_multicriterio:.2f})**.'); pairs=t['pairs']; rf=pairs[((pairs.modelo_A=='Random Forest')&(pairs.modelo_B=='XGBoost'))|((pairs.modelo_B=='Random Forest')&(pairs.modelo_A=='XGBoost'))]; show_table(rf,['modelo_A','modelo_B','diferencia_A_menos_B','ic_bonf_inf','ic_bonf_sup','resultado_ajustado']); show_chart(evidence_image(ep,1,'intervalos_pareados.png'),'Intervalos pareados: evidencia inventariada V3.2.')
    elif idx==7 and q is not None:
        show_table(q,['modelo','rmse','mae','r2','nasa_score','sobreestimaciones_gt30']); st.bar_chart(q.set_index('modelo')['rmse']); st.caption(f'Benchmark histórico: {bp.name}. No comparar NASA Score total con NASA Score por fila OOF.')
    elif idx==8:
        mode=st.radio('Evidencia SHAP histórica V2',['Global','Caso motor 50'],horizontal=True,key='present_shap'); name='01_shap_bar_global_v2.png' if mode=='Global' else '03_shap_waterfall_motor50_v2.png'; opts=[BASE/'evidencias_shap_v2'/name,BASE/name]; p=next((x for x in opts if x.is_file()),None); show_chart(p,'Archivo SHAP histórico V2 del proyecto; separado del expediente V3.2.'); st.caption('No se ha recalculado SHAP ni verificado su hash contra el expediente.')
    elif idx==9 and t is not None:
        show_table(t['multisensor'].sort_values('rmse'),['modelo','rmse','rmse_perturbado_max','sobreestimacion_pct']); show_chart(evidence_image(ep,5,'rf_precision_robustez.png'),'Pareto: precisión y peor RMSE individual.'); st.caption('La frontera cambia al incorporar otros objetivos.')
    elif idx==10 and t is not None:
        a,b,c=st.columns(3); a.metric('Elegibles',m['elegibles']); b.metric('Bloqueados',m['bloqueados']); c.metric('Promoción','NO'); show_table(t['decisions'],['modelo','decision','criterios_cumplidos','motivos']); st.caption(f"Expediente: {m['id']} · Origen: {m['origen_v31']}"); st.warning('Prototipo académico: perturbaciones artificiales, análisis retrospectivo y reglas exploratorias. No es una aplicación aeronáutica certificada.')
    elif idx in (6,7,9,10): st.info('Resultados no disponibles: selecciona una fuente válida.')
    with st.expander('Guion y recordatorio para el expositor',expanded=False): st.write(notes)
    script='\n\n'.join(f'{i+1:02d}. {s[0]} ({clock(s[1])})\nPalabras clave: {s[2]}\n{s[3]}' for i,s in enumerate(SLIDES)); st.download_button('Descargar guion de 15 minutos',script,file_name='guion_sustentacion_v33.txt',mime='text/plain',key='present_download')
    st.caption('Modo documental: no realiza entrenamientos, cambios de parámetros ni operaciones sobre MLflow.')
