from pathlib import Path
import json, io, zipfile
import pandas as pd
import streamlit as st
BASE=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='RUL Lab | Optimización V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 3 | Optimización de hiperparámetros')
st.caption('Validación cruzada anidada por motor · Solo datos de desarrollo FD001')
root=BASE/'benchmark_v32_paso3_resultados'; runs=sorted([p for p in root.glob('*') if (p/'manifiesto.json').exists()],reverse=True)
if not runs:
    st.info('Ejecuta optimizacion_v32.py --run con la carpeta V3.1 desde CMD.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8')); s=pd.read_csv(run/'resumen.csv'); c=pd.read_csv(run/'comparacion_base_optimizado.csv'); ch=pd.read_csv(run/'selecciones.csv'); trials=pd.read_csv(run/'busqueda_interna.csv'); best=s[s.variante=='optimizado'].sort_values('rmse').iloc[0]
a,b,d,e=st.columns(4); a.metric('Particiones externas',meta['folds_externos']); b.metric('Particiones internas',meta['folds_internos']); d.metric('Mejor RMSE optimizado OOF',best.modelo); e.metric('RMSE',f'{best.rmse:.4f} ciclos')
st.info('Los folds externos no eligen hiperparámetros. Los resultados son complementarios, no una prueba independiente ni una decisión automática de promoción.')
tabs=st.tabs(['Resultados externos','Comparación pareada','Configuraciones elegidas','Búsqueda interna','Informe y evidencias'])
with tabs[0]:
    st.dataframe(s.round(4),hide_index=True,use_container_width=True); st.image(str(run/'01_rmse_anidado.png')); st.dataframe(pd.read_csv(run/'metricas_folds.csv').round(4),hide_index=True,use_container_width=True)
with tabs[1]:
    st.caption('Delta = RMSE optimizado − base. Negativo favorece optimización. IC ajustados para tres contrastes.'); st.dataframe(c.round(4),hide_index=True,use_container_width=True); st.image(str(run/'02_diferencias.png'))
with tabs[2]:
    st.caption('Configuración 0 es la base. Se muestran las modificaciones de hiperparámetros respecto a ella.'); st.dataframe(ch.round(4),hide_index=True,use_container_width=True); st.image(str(run/'03_selecciones.png')); st.json(meta['grid'])
with tabs[3]:
    family=st.selectbox('Familia',list(meta['grid'])); fold=st.selectbox('Fold externo',sorted(trials.fold_externo.unique())); st.dataframe(trials[(trials.modelo==family)&(trials.fold_externo==fold)].sort_values('rmse_interno').round(4),hide_index=True,use_container_width=True); st.caption('RMSE calculado con predicciones internas OOF. El menor RMSE selecciona la configuración.'); st.dataframe(pd.read_csv(run/'metricas_internas.csv').query('modelo == @family and fold_externo == @fold').round(4),hide_index=True,use_container_width=True)
with tabs[4]:
    st.markdown((run/'informe.md').read_text(encoding='utf-8')); st.json(meta,expanded=False)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file(): z.write(p,p.name)
    st.download_button('Descargar evidencias ZIP',buf.getvalue(),f'V32_Paso3_{run.name}.zip','application/zip')
