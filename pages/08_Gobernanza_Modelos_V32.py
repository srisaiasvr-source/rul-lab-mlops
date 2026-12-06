from pathlib import Path
import io, zipfile
import pandas as pd
import streamlit as st
from gobernanza_v32 import ROOT, DEFAULT, LABELS, evaluate, readj
BASE=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='RUL Lab | Gobernanza V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 6 | Gobernanza de modelos')
st.caption('Reglas de revisión · Precisión · Riesgo · Robustez · Evidencia auditable')
runs=sorted([p for p in (BASE/ROOT).glob('*') if (p/'manifiesto.json').is_file()],reverse=True)
if not runs: st.info('Ejecuta gobernanza_v32.py --run con la ejecución V3.1.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); m=readj(run/'manifiesto.json'); df=pd.read_csv(run/'decisiones.csv'); checks=pd.read_csv(run/'controles.csv'); candidates=pd.read_csv(run/'candidatos.csv')
st.warning('Política exploratoria sobre OOF retrospectivo. Ningún modelo se promociona automáticamente. No es certificación ni prueba de no inferioridad.')
a,b,c=st.columns(3); a.metric('Referencia',m['referencia']); b.metric('Elegibles para revisión',int((df.decision=='ELEGIBLE_PARA_REVISION').sum())); c.metric('Bloqueados',int((df.decision=='BLOQUEADO_POR_REGLAS').sum()))
t=st.tabs(['Decisión oficial del análisis','Controles y límites','Simulador exploratorio','Intervalos','Informe y evidencias'])
with t[0]:
    st.dataframe(df.round(4),hide_index=True,use_container_width=True); st.caption('No dominado se refiere solo a precisión y peor drift individual. No implica cumplimiento de las reglas.')
    st.subheader('Requisitos pendientes antes de promoción'); st.markdown('\n'.join('- '+s for s in m['requisitos_pendientes']))
with t[1]:
    name=st.selectbox('Candidato',df.modelo.tolist()); st.dataframe(checks[checks.modelo==name].replace({'criterio':LABELS}).round(4),hide_index=True,use_container_width=True); st.json(m['politica'])
with t[2]:
    st.info('Los ajustes son análisis de sensibilidad y NO sustituyen la política registrada. No elegir tolerancias retrospectivamente para justificar una promoción.')
    p=dict(rmse_tolerancia_ciclos=st.slider('Tolerancia RMSE (ciclos)',0.,2.,0.,.1),nasa_tolerancia_por_fila=st.slider('Tolerancia NASA por fila',0.,5.,0.,.1),sobreestimacion_tolerancia_pp=st.slider('Tolerancia de sobreestimaciones (puntos porcentuales)',0.,3.,0.,.1),mejora_drift_individual_pct=st.slider('Reducción mínima peor drift individual (%)',0.,50.,10.,1.),drift_simultaneo_tolerancia_ciclos=st.slider('Tolerancia peor drift simultáneo (ciclos)',0.,5.,0.,.1))
    sim,_=evaluate(candidates,p); st.dataframe(sim[['modelo','decision','criterios_cumplidos','motivos','promocion_autorizada']],hide_index=True,use_container_width=True)
with t[3]:
    st.caption('Intervalos heredados del Paso 4: referencia RF optimizado. No son intervalos frente a RF base ni pruebas de no inferioridad.')
    st.dataframe(pd.read_csv(run/'intervalos_vs_rf_optimizado.csv').round(4),hide_index=True,use_container_width=True)
with t[4]:
    st.markdown((run/'informe.md').read_text(encoding='utf-8')); st.json(m,expanded=False)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file(): z.write(p,p.name)
    st.download_button('Descargar evidencias ZIP',buf.getvalue(),f'V32_Paso6_{run.name}.zip','application/zip')
