from pathlib import Path
import io, json, zipfile
import pandas as pd
import streamlit as st
from pareto_v32 import OBJECTIVES, LABELS
BASE=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='RUL Lab | Pareto V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 5 | Frontera de Pareto')
st.caption('Precisión · Riesgo · Robustez · Validación agrupada OOF')
runs=sorted([p for p in (BASE/'benchmark_v32_paso5_resultados').glob('*') if (p/'manifiesto.json').is_file()],reverse=True)
if not runs:
    st.info('Ejecuta pareto_v32.py --run con la ejecución V3.1.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8')); allrows=pd.read_csv(run/'fronteras.csv'); pairs=pd.read_csv(run/'dominancias.csv')
st.info('Dominancia puntual, no significancia estadística ni certificación. Sin entrenamiento, test oficial o promoción.')
labels={'rf':'6 variantes Random Forest','ampliado':'9 candidatos: RF y algoritmos base V3.1'}; modes={'precision_robustez':'Precisión y peor drift individual','precision_riesgo_robustez':'Precisión, riesgo y peor drift individual','criterios_v31':'Cuatro criterios originales (sin pesos)','estres_simultaneo':'Precisión y peor estrés simultáneo'}
col1,col2=st.columns(2)
with col1: scope=st.radio('Alcance',list(labels),format_func=labels.get)
with col2: mode=st.selectbox('Objetivos',[m for m in modes if scope=='rf' or m!='estres_simultaneo'],format_func=modes.get)
keys=OBJECTIVES[mode]; df=allrows[(allrows.alcance==scope)&(allrows.analisis==mode)].copy(); q=df[df.no_dominado.astype(str).str.lower()=='true']; n=len(q)
a,b,c=st.columns(3); a.metric('Candidatos',len(df)); b.metric('No dominados',n); c.metric('Dominados',len(df)-n)
st.write('**Frontera:** '+', '.join(q.modelo))
tabs=st.tabs(['Frontera','Dominancia y capas','Evidencias'])
with tabs[0]:
    st.caption('Todos los objetivos se minimizan. Un modelo no dominado ofrece un compromiso que ningún otro mejora simultáneamente.')
    plot=run/f'{scope}_{mode}.png'
    if plot.exists(): st.image(str(plot))
    st.dataframe(df[['numero_grafico','modelo']+keys+['no_dominado','capa_pareto']].round(4).rename(columns=LABELS),hide_index=True,use_container_width=True)
    if mode!='estres_simultaneo' and scope=='ampliado': st.caption('Los GB/XGBoost optimizados no se incluyen porque no se evaluaron con el mismo protocolo de drift.')
with tabs[1]:
    st.dataframe(df[['modelo','capa_pareto','numero_dominadores','dominado_por']],hide_index=True,use_container_width=True)
    st.dataframe(pairs[(pairs.alcance==scope)&(pairs.analisis==mode)][['dominador','dominado']],hide_index=True,use_container_width=True)
with tabs[2]:
    st.markdown((run/'informe.md').read_text(encoding='utf-8')); st.json(meta,expanded=False)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file(): z.write(p,p.name)
    st.download_button('Descargar evidencias ZIP',buf.getvalue(),f'V32_Paso5_{run.name}.zip','application/zip')
