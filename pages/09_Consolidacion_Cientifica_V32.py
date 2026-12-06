from pathlib import Path
import pandas as pd
import streamlit as st
from consolidar_v32 import ROOT, readj, verify
BASE=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='RUL Lab | Cierre V3.2',layout='wide')
st.title('RUL Lab V3.2 · Paso 7 | Consolidación científica')
st.warning('Evaluación experimental retrospectiva. Ningún modelo se promociona automáticamente. No constituye certificación aeronáutica.')
runs=sorted([p for p in (BASE/ROOT).glob('*') if (p/'inventario_sha256.csv').is_file()],reverse=True)
if not runs: st.info('Ejecuta consolidar_v32.py --run con la ejecución V3.1.'); st.stop()
p=st.selectbox('Expediente',runs,format_func=lambda x:x.name); m=readj(p/'manifiesto.json')
a,b,c=st.columns(3); a.metric('Elegibles',m['elegibles']); b.metric('Bloqueados',m['bloqueados']); c.metric('Promoción','NO')
t=st.tabs(['Informe consolidado','Decisión','Trazabilidad','Gráficos','Descargas'])
with t[0]: st.markdown((p/'informe_consolidado.md').read_text(encoding='utf-8'))
with t[1]: st.dataframe(pd.read_csv(p/'decisiones.csv'),hide_index=True,use_container_width=True)
with t[2]:
    st.dataframe(pd.DataFrame(m['origenes']),hide_index=True,use_container_width=True)
    if st.button('Verificar integridad de archivos'):
        try: st.success(f'{verify(p)} archivos coinciden con el inventario SHA-256.')
        except Exception as exc: st.error(str(exc))
    st.dataframe(pd.read_csv(p/'inventario_sha256.csv'),hide_index=True,use_container_width=True)
with t[3]:
    imgs=sorted((p/'evidencias').rglob('*.png'))
    if imgs:
        q=st.selectbox('Gráfico',imgs,format_func=lambda x:x.relative_to(p/'evidencias').as_posix()); st.image(str(q))
    else: st.info('No hay gráficos en el expediente.')
with t[4]:
    st.download_button('Descargar expediente completo', (p/'expediente_v32.zip').read_bytes(),f'RUL_Lab_V32_{p.name}.zip','application/zip')
    st.download_button('Descargar informe Markdown',(p/'informe_consolidado.md').read_bytes(),'informe_consolidado.md','text/markdown')
    st.caption('Antes de compartir, revisa los manifiestos: pueden contener rutas locales. El ZIP conserva los CSV de predicciones y evidencias, no archivos de modelos.')
