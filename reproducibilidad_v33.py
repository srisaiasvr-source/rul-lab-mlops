"""Página de consulta de resultados de reproducibilidad V3.3."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from repro_evidencia_v33 import BASE, EXPECTED, STATES, ATOL, load, connect, find_runs, EXPERIMENT

LABELS={'0':'Validación cruzada','1':'Comparación pareada','2':'Sensibilidad','3':'Optimización','4':'Multisensor','5':'Pareto','6':'Gobernanza','7':'Consolidación','historico':'Benchmark histórico'}

def render_reproducibilidad():
    st.markdown('''<div style="background:linear-gradient(120deg,#0b1830,#174376);color:#fff;border-radius:14px;padding:28px 30px;margin-bottom:12px"><small>RUL LAB / REPRODUCIBILIDAD / V3.3</small><h1 style="color:white;margin:12px 0">Laboratorio de reproducibilidad</h1><p>Reentrenamiento desde cero · Comparación de evidencias · Trazabilidad</p></div>''',unsafe_allow_html=True)
    st.caption('Consulta documental de una réplica existente. No realiza entrenamientos ni modifica resultados.')
    w=BASE/'reproduccion_desde_cero'
    try: d,s,raw,_=load(w)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        st.warning(f'No se pudo leer la reproducción: {exc}');st.code('python reproducir_desde_cero.py --ejecutar --hasta 7 --historico',language='bash');return
    st.caption(f"Expediente original: {s['origen']} · Tolerancia absoluta: {ATOL:.6f} (rtol=0)")
    cs=st.columns(4)
    cs[0].metric('Comprobaciones',f"{s['total']} / {s['esperadas']}")
    cs[1].metric('Satisfactorias',f"{s['porcentaje']:.2f}%")
    cs[2].metric('Exactas',s['conteos']['EXACTO'])
    cs[3].metric('Dentro de tolerancia',s['conteos']['TOLERANCIA'])
    st.progress(s['porcentaje']/100)
    if s['estado']=='SATISFACTORIO': st.success('Las comprobaciones previstas están satisfechas según el informe generado.')
    else: st.warning('Estado del informe: '+s['estado'])
    st.caption(f"Fuera de tolerancia: {s['conteos']['DIFERENTE']} · No verificadas: {s['conteos']['NO_VERIFICADO']} · Faltantes: {len(s['faltantes'])}")
    tabs=st.tabs(['Comparación por etapa','Diferencias numéricas','Decisiones y particiones','Entorno y trazabilidad','MLflow y descarga'])
    with tabs[0]:
        table=pd.crosstab(d.etapa,d.estado).reindex(index=list(EXPECTED),columns=STATES,fill_value=0);table.index=[LABELS[x] for x in table.index];table.index.name='Etapa'
        st.bar_chart(table,stack=True,color=['#15803d','#2463be','#dc2626','#d97706'])
        st.dataframe(table,use_container_width=True)
        st.caption('Cada comprobación corresponde a una tabla o condición, no a un motor ni a una predicción individual.')
        stage=st.selectbox('Filtrar por etapa',['Todas',*EXPECTED],format_func=lambda x:LABELS.get(x,x))
        status=st.multiselect('Estados',STATES,default=STATES)
        subset=d[d.estado.isin(status)]
        if stage!='Todas': subset=subset[subset.etapa.eq(stage)]
        st.dataframe(subset,hide_index=True,use_container_width=True)
        if s['faltantes']: st.dataframe(pd.DataFrame(s['faltantes'],columns=['etapa','tabla']),hide_index=True)
    with tabs[1]:
        st.metric('Máxima diferencia numérica registrada', 'No registrada' if s['max_diferencia'] is None else f"{s['max_diferencia']:.9g}")
        st.caption('Máximo de diferencias absolutas reportadas entre columnas numéricas comparadas; no representa un RMSE ni tiene una única unidad. Se excluyen los tiempos de ejecución.')
        numeric=d.dropna(subset=['max_diferencia_numerica']).copy();numeric['comprobacion']=numeric.etapa+' / '+numeric.tabla
        if not numeric.empty:
            st.bar_chart(numeric.set_index('comprobacion').max_diferencia_numerica)
            st.dataframe(numeric[['etapa','tabla','estado','filas','max_diferencia_numerica','detalle']].sort_values('max_diferencia_numerica',ascending=False),hide_index=True,use_container_width=True)
        st.markdown('**EXACTO:** igualdad en los campos comparados. **TOLERANCIA:** diferencias numéricas admisibles, sin diferencias categóricas detectadas.')
    with tabs[2]:
        if s['cierre'] is None: st.info('No se localizaron los dos manifiestos de cierre. El cotejo directo no está disponible.')
        else:
            c=s['cierre'];st.dataframe(pd.DataFrame({'Original':c['original'],'Reproducción':c['reproduccion']}).astype(str),use_container_width=True)
            if c['coincide']: st.success('Los valores de cierre coinciden y el hash del manifiesto original es el esperado.')
            else: st.error('Inconsistencia de cierre o hash original.')
        cond=d.tabla.str.contains('Partici|selecciones|dominancias|Decision de cierre|frecuencias',case=False,regex=True)
        st.dataframe(d.loc[cond,['etapa','tabla','estado','detalle']],hide_index=True,use_container_width=True)
        st.caption('No se autoriza una promoción de modelos desde esta interfaz.')
    with tabs[3]:
        st.subheader('Entorno documentado durante la preparación')
        st.dataframe(pd.DataFrame(list(s['versiones'].items()),columns=['Librería','Versión']),hide_index=True,use_container_width=True)
        diffs=[{'etapa':e,'libreria':k,**v} for e,group in s['diferencias_versiones'].items() for k,v in group.items()]
        if diffs: st.dataframe(pd.DataFrame(diffs),hide_index=True,use_container_width=True)
        else: st.info('No se documentaron diferencias en las versiones comparadas.')
        st.subheader('Ejecuciones de la réplica');st.dataframe(pd.DataFrame([(LABELS.get(k,k),v) for k,v in s['etapas'].items()],columns=['Etapa','ID']),hide_index=True,use_container_width=True)
        st.code('SHA-256 CSV: '+s['sha256_csv']+'\nSHA-256 configuración: '+s['sha256_config'],language=None)
        freeze=w/'requirements_entorno_actual.txt'
        if freeze.is_file(): st.download_button('Descargar versiones instaladas',freeze.read_bytes(),file_name=freeze.name)
        st.warning('Alcance: mismo entorno de trabajo y variables preseleccionadas. No demuestra reproducibilidad entre equipos, selección de variables desde cero ni independencia de FD001. Esta página lee el informe existente; no recalcula sus comparaciones.')
    with tabs[4]:
        st.subheader('Registro MLflow');st.caption(EXPERIMENT)
        if st.checkbox('Consultar registro MLflow local',key='repro33_connect'):
            try:
                client=connect(); rr=find_runs(client,s)
                if rr: st.dataframe(pd.DataFrame([{'run_id':r.info.run_id,'estado':r.info.status} for r in rr]),hide_index=True,use_container_width=True)
                else: st.info('No se encontró registro con ambos hashes.')
                st.caption('Cotejo de etiquetas de hash; no descarga ni verifica bytes de artefactos remotos.')
            except Exception as exc: st.warning(f'MLflow no disponible: {exc}')
        st.code('python repro_evidencia_v33.py --mlflow',language='bash')
        st.caption('Ejecutar desde CMD con MLflow activo. Evita volver a registrar un run FINISHED con ambos hashes coincidentes.')
        st.download_button('Descargar comparación CSV',raw,file_name='comparacion_reproducibilidad.csv',mime='text/csv')
        st.download_button('Descargar resumen JSON',json.dumps(s,ensure_ascii=False,indent=2),file_name='resumen_reproducibilidad.json',mime='application/json')
