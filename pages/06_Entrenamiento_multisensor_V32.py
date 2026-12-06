from pathlib import Path
import io, json, zipfile
import pandas as pd
import streamlit as st
BASE=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='RUL Lab | Multisensor V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 4 | Entrenamiento multisensor')
st.caption('Ablación de estrategias de aumento · Validación agrupada por motor · Sin test oficial')
runs=sorted([p for p in (BASE/'benchmark_v32_paso4_resultados').glob('*') if (p/'manifiesto.json').is_file()],reverse=True)
if not runs:
    st.info('Ejecuta multisensor_v32.py --run con la ejecución V3.1.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8')); r=pd.read_csv(run/'ranking.csv'); d=pd.read_csv(run/'drift_agrupado.csv'); c=pd.read_csv(run/'comparacion_pareada.csv'); best=r.loc[r.rmse.idxmin()]; robust=r.loc[r.rmse_perturbado_max.idxmin()]
a,b,e,f=st.columns(4); a.metric('Candidatos',len(r)); b.metric('Menor RMSE limpio',best.modelo,f'{best.rmse:.4f} ciclos'); e.metric('Menor RMSE máximo bajo drift',robust.modelo,f'{robust.rmse_perturbado_max:.4f} ciclos'); f.metric('Menor costo exploratorio',r.iloc[0].modelo)
st.info('Las configuraciones optimizadas se eligen dentro del fold, según el paso 3. No se usa test oficial, no se cambia el modelo publicado y no se afirma seguridad operacional.')
tabs=st.tabs(['Comparación','Sensor 14','Robustez','Intervalos','Estrategias','Informe y evidencias'])
with tabs[0]:
    cols=['ranking','modelo','rmse','mae','r2','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct','rmse_perturbado_max','costo_multicriterio']; st.dataframe(r[cols].round(4),hide_index=True,use_container_width=True); st.image(str(run/'01_rmse.png')); st.image(str(run/'05_compromiso.png'))
with tabs[1]:
    st.image(str(run/'03_sensor14.png')); st.dataframe(r[['modelo','sensor14_medio_positivo_pct','sensor14_rmse_max']].round(4),hide_index=True); st.dataframe(d[(d.tipo=='individual')&(d.sensor=='sensor_14')].round(4),hide_index=True,use_container_width=True)
with tabs[2]:
    st.image(str(run/'02_robustez.png')); sensor=st.selectbox('Sensor / estrés simultáneo',meta['sensores']+['TODOS']); q=d[d.sensor==sensor]; st.line_chart(q.pivot(index='desviaciones',columns='modelo',values='rmse')); st.dataframe(q.round(4),hide_index=True,use_container_width=True); st.caption('El estrés simultáneo no participa en el costo. La degradación relativa debe interpretarse junto al error absoluto.')
with tabs[3]:
    st.caption('Delta negativo favorece al candidato frente a RF optimizado sin aumento. Cinco contrastes con ajuste Bonferroni; predicciones OOF fijas.'); st.dataframe(c.round(4),hide_index=True,use_container_width=True); st.image(str(run/'04_diferencias.png'))
with tabs[4]:
    st.json(meta['candidatos']); st.dataframe(pd.read_csv(run/'configuraciones.csv'),hide_index=True,use_container_width=True); st.dataframe(pd.read_csv(run/'metricas_folds.csv').round(4),hide_index=True,use_container_width=True)
with tabs[5]:
    st.markdown((run/'informe.md').read_text(encoding='utf-8')); st.json(meta,expanded=False)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file(): z.write(p,p.name)
    st.download_button('Descargar evidencias ZIP',buf.getvalue(),f'V32_Paso4_{run.name}.zip','application/zip')
