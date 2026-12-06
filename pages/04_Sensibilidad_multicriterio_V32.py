from pathlib import Path
import sys, json, io, zipfile
import pandas as pd
import streamlit as st
BASE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(BASE))
from sensibilidad_multicriterio_v32 import KEYS,LABELS,DEFAULT,evaluate
st.set_page_config(page_title='RUL Lab | Sensibilidad V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 2 | Sensibilidad multicriterio')
st.caption('Métricas OOF de V3.1 · Sin reentrenamiento · Sin test oficial')
root=BASE/'benchmark_v32_paso2_resultados'; runs=sorted([p for p in root.glob('*') if (p/'manifiesto.json').exists()],reverse=True)
if not runs:
    st.info('Ejecuta sensibilidad_multicriterio_v32.py --run con la carpeta de resultados V3.1.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8')); df=pd.read_csv(run/'metricas_origen.csv'); freq=pd.read_csv(run/'frecuencias.csv')
a,b,c=st.columns(3); a.metric('Combinaciones',f"{meta['escenarios']:,}"); b.metric('Ganador original',' / '.join(meta['ganadores_base'])); c.metric('Mayor cuota de escenarios',freq.iloc[0].modelo)
st.info('Las frecuencias de la cuadrícula no son probabilidades de superioridad. No se cambian los pesos de referencia ni se promociona automáticamente un modelo.')
tabs=st.tabs(['Frecuencia de ganadores','Escenarios de referencia','Cambios cercanos','Simulador','Informe y evidencias'])
with tabs[0]:
    st.image(str(run/'frecuencia_ganadores.png')); st.dataframe(freq.round(4),hide_index=True,use_container_width=True)
with tabs[1]:
    st.dataframe(pd.read_csv(run/'escenarios_referencia.csv').round(4),hide_index=True,use_container_width=True); st.image(str(run/'ranking_original.png'))
with tabs[2]:
    st.caption('Combinaciones más cercanas que excluyen al ganador original del primer lugar. Distancia en puntos porcentuales trasladados.')
    st.dataframe(pd.read_csv(run/'cambios_cercanos.csv').round(4),hide_index=True,use_container_width=True)
with tabs[3]:
    cols=st.columns(4); weights=[col.slider(label,0,100,int(w),5,key='p2_'+k) for col,label,w,k in zip(cols,LABELS,DEFAULT,KEYS)]
    if sum(weights):
        r=evaluate(df,weights); st.caption('Pesos normalizados: '+', '.join(f'{x/sum(weights)*100:.1f}%' for x in weights)); st.metric('Primer lugar',' / '.join(r.loc[r.empate_primer_lugar,'modelo'])); st.dataframe(r.round(4),hide_index=True,use_container_width=True)
        st.download_button('Descargar simulación CSV',r.to_csv(index=False).encode('utf-8-sig'),'simulacion.csv','text/csv')
    else: st.warning('Asigna al menos un peso positivo.')
with tabs[4]:
    st.markdown((run/'informe.md').read_text(encoding='utf-8')); st.json(meta,expanded=False)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file(): z.write(p,p.name)
    st.download_button('Descargar evidencias ZIP',buf.getvalue(),f'V32_Paso2_{run.name}.zip','application/zip')
