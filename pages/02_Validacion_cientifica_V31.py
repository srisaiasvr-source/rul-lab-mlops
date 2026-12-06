"""Página adicional de Streamlit: no modifica app.py ni el benchmark V3.0."""
from pathlib import Path
import sys, io, json, zipfile
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from benchmark_v31 import CRITERIA, REF, ranking
st.set_page_config(page_title='RUL Lab | Validación científica V3.1',page_icon='📊',layout='wide')
st.title('RUL Lab | Validación científica V3.1')
st.caption('NASA C-MAPSS FD001 · Validación agrupada · Selección multicriterio · Incertidumbre')
st.info('Evaluación complementaria con los 100 motores de train. Los motores se separan por fold; no se consulta el test oficial. Los resultados históricos de V1/V2 permanecen intactos.')
root=BASE/'benchmark_v31_resultados'
runs=sorted([p for p in root.glob('*') if (p/'manifiesto.json').is_file()],reverse=True)
with st.expander('Ejecutar evaluación V3.1',expanded=not runs):
    st.code('python benchmark_v31.py --folds 5 --bootstrap 2000',language='bash')
    st.caption('Añade --mlflow si el servidor local está iniciado. El proceso se ejecuta desde la terminal, no desde la página.')
    if st.button('Actualizar resultados'): st.rerun()
if not runs:
    st.warning('No hay ejecuciones completas de V3.1. Ejecuta el comando para calcular resultados reales.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name)
meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8')); r=pd.read_csv(run/'ranking.csv'); folds=pd.read_csv(run/'metricas_folds.csv'); ci=pd.read_csv(run/'intervalos.csv'); diff=pd.read_csv(run/'diferencias_pareadas.csv'); drift=pd.read_csv(run/'drift_agrupado.csv')
a,b,c,d=st.columns(4); a.metric('Motores de desarrollo',meta['motores']); b.metric('Particiones',meta['folds']); c.metric('Menor RMSE OOF',meta['ganador_rmse']); d.metric('Mejor costo ponderado',meta['ganador_multicriterio'])
tabs=st.tabs(['Validación cruzada','Intervalos y diferencias','Selección multicriterio','Robustez','Informe y evidencias'])
with tabs[0]:
    st.markdown('Cada motor aparece una sola vez en validación. OOF significa predicciones sobre motores que el modelo de ese fold no vio durante el entrenamiento.')
    cols=['modelo','rmse','mae','r2','nasa_score_por_fila','sobreestimacion_pct','rmse_fold_media','rmse_fold_sd']
    st.dataframe(r[cols].sort_values('rmse').round(4),hide_index=True,use_container_width=True)
    st.image(str(run/'graficos'/'05_variacion_folds.png'),caption='Distribución de RMSE de los folds')
    st.dataframe(folds[['fold','modelo','motores_train','motores_val','rmse','mae','r2','nasa_score_por_fila']].round(4),hide_index=True,use_container_width=True)
    with st.expander('Ver separación de motores'): st.json(meta['particiones'])
with tabs[1]:
    st.markdown('**Bootstrap pareado por motor:** se remuestrean motores completos con las mismas selecciones para todos los candidatos. No se reentrenan los modelos por remuestra.')
    metric=st.selectbox('Indicador',['rmse','mae','nasa_score_por_fila','sobreestimacion_pct']); q=ci[ci.metrica==metric].sort_values('estimacion'); st.dataframe(q.round(4),hide_index=True,use_container_width=True)
    fig,ax=plt.subplots(figsize=(9,4)); ax.hlines(q.modelo,q.ic95_inf,q.ic95_sup,color='#2563eb',lw=2); ax.scatter(q.estimacion,q.modelo,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel(metric+' · IC 95%'); ax.grid(axis='x',alpha=.2); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    q=diff[diff.metrica==metric].copy(); q['interpretacion']=q.apply(lambda z:'V2 menor (IC excluye 0)' if z.ic95_sup<0 else ('Comparador menor (IC excluye 0)' if z.ic95_inf>0 else 'IC incluye 0: diferencia no concluyente'),axis=1)
    st.dataframe(q.round(4),hide_index=True,use_container_width=True)
    fig,ax=plt.subplots(figsize=(9,4)); ax.hlines(q.comparador,q.ic95_inf,q.ic95_sup,color='#7c3aed',lw=2); ax.scatter(q.diferencia,q.comparador,color='#7c3aed'); ax.axvline(0,ls='--',color='gray'); ax.set_xlabel('V2 − comparador · '+metric); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption('Intervalos exploratorios individuales, condicionados a las predicciones OOF; sin ajuste por comparaciones múltiples. No demuestran equivalencia cuando incluyen cero.')
with tabs[2]:
    st.markdown('Ranking por costo normalizado min-max: 0 es mejor y 100 peor entre estos candidatos. El criterio primario de RMSE se mantiene visible. Los pesos son una propuesta exploratoria, no un requisito aeronáutico.')
    labels={'rmse':'RMSE','nasa_score_por_fila':'NASA Score por fila','sobreestimacion_pct':'Sobreestimaciones >30 ciclos','drift_medio_positivo_pct':'Degradación media positiva'}
    cols=st.columns(4); weights={k:cols[i].slider(labels[k],0,100,int(w*100),5,key='v31_'+k) for i,(k,w) in enumerate(CRITERIA.items())}
    if sum(weights.values())==0: st.warning('Asigna al menos un peso positivo.')
    else:
        rr=ranking(r.drop(columns=['ranking']),weights); st.metric('Mejor con estos pesos',rr.iloc[0].modelo); st.dataframe(rr[['ranking','modelo','rmse','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct','costo_multicriterio']].round(4),hide_index=True,use_container_width=True)
        fig,ax=plt.subplots(figsize=(9,4)); ax.barh(rr.modelo,rr.costo_multicriterio,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel('Costo multicriterio'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.caption('Los cambios en pesos son un análisis de sensibilidad en pantalla, no modifican el informe base ni seleccionan un modelo de producción.')
        st.download_button('Exportar ranking interactivo CSV',rr.to_csv(index=False).encode('utf-8-sig'),'ranking_sensibilidad.csv','text/csv')
with tabs[3]:
    st.markdown('Perturbaciones individuales de sensores en cada fold de validación, usando la desviación estándar del fold de entrenamiento. Las etiquetas RUL se mantienen fijas.')
    st.image(str(run/'graficos'/'04_robustez_sensores.png'),caption='Degradación positiva media de RMSE por sensor')
    sensor=st.selectbox('Sensor',sorted(drift.sensor.unique())); q=drift[drift.sensor==sensor]; fig,ax=plt.subplots(figsize=(9,4));
    for name in r.modelo:
        z=q[q.modelo==name].sort_values('desviaciones'); ax.plot(z.desviaciones,z.delta_rmse_pct,'o-',label=name)
    ax.axhline(0,color='gray',ls='--'); ax.set(xlabel='Perturbación (desviaciones estándar)',ylabel='Variación RMSE (%)'); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.dataframe(q.round(4),hide_index=True,use_container_width=True); st.caption('Degradación positiva = max(0, variación). No se infiere falla mecánica ni robustez operacional.')
with tabs[4]:
    report=(run/'informe_cientifico.md').read_text(encoding='utf-8'); st.markdown(report); st.download_button('Descargar informe Markdown',report,'informe_cientifico.md','text/markdown')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(run))
    st.download_button('Descargar todas las evidencias (ZIP)',buf.getvalue(),f'V31_{run.name}.zip','application/zip'); st.code(f'python benchmark_v31.py --register-only "{run.relative_to(BASE)}"',language='bash'); st.caption('MLflow: experimento RUL_Lab_FD001_Benchmark_V31; no altera registros previos.'); st.json(meta,expanded=False)
