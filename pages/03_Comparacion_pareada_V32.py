from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title='RUL Lab | Comparación pareada',layout='wide')
st.title('RUL Lab V3.2 · Paso 1 | Comparación pareada')
st.caption('Predicciones OOF de V3.1 · Sin reentrenamiento · Sin test oficial')
root=Path(__file__).resolve().parent.parent/'benchmark_v32_paso1_resultados'
runs=sorted([p for p in root.glob('*') if (p/'comparaciones.csv').exists()],reverse=True)
if not runs:
    st.info('Ejecuta comparacion_pareada_v32.py con --run y la carpeta de resultados V3.1.'); st.stop()
run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name); df=pd.read_csv(run/'comparaciones.csv')
st.markdown((run/'informe.md').read_text(encoding='utf-8'))
st.dataframe(df,hide_index=True,use_container_width=True)
st.image(str(run/'intervalos_pareados.png'))
st.download_button('Descargar tabla CSV',(run/'comparaciones.csv').read_bytes(),'comparaciones.csv','text/csv')
st.download_button('Descargar gráfico PNG',(run/'intervalos_pareados.png').read_bytes(),'intervalos_pareados.png','image/png')
with st.expander('Manifiesto de trazabilidad'):
    st.code((run/'manifiesto.json').read_text(encoding='utf-8'),language='json')
