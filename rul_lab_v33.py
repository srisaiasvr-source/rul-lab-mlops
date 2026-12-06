"""Entrada unificada. Ejecutar con streamlit run rul_lab_v33.py."""
from pathlib import Path
import streamlit as st
from dashboard_v33 import render_dashboard
from crisp_dm_v33 import render_crisp_dm
from mlflow_v33 import render_mlflow
from presentacion_v33 import render_presentacion
from reproducibilidad_v33 import render_reproducibilidad
BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='RUL Lab V3.3', page_icon='✈️', layout='wide', initial_sidebar_state='expanded')
# Mantener los scripts originales como páginas, con su propio __file__ y widgets.
sections = {'Inicio': [st.Page(render_dashboard, title='Dashboard científico', icon=':material/dashboard:', default=True), st.Page(render_crisp_dm, title='Metodología CRISP-DM', url_path='crisp-dm', icon=':material/account_tree:')]}
sections["Inicio"].append(st.Page(render_presentacion,title="Modo sustentación",url_path="sustentacion",icon=":material/slideshow:"))
missing = []
def add(group, file, title, slug, icon):
    if (BASE/file).is_file():
        sections.setdefault(group, []).append(st.Page(file, title=title, url_path=slug, icon=icon))
    else:
        missing.append(file)
add('Laboratorio predictivo','app.py','Predicción · SHAP · Drift','laboratorio',':material/monitoring:')
# El nombre del Turbofan puede variar según la instalación.
turbos = sorted((BASE/'pages').glob('*Turbofan*.py'))
if not turbos:
    turbos = sorted(p for p in (BASE/'pages').glob('*.py') if 'turbofan' in p.name.lower())
if turbos:
    add('Laboratorio predictivo',turbos[0].relative_to(BASE).as_posix(),'Turbofan interactivo','turbofan',':material/flight:')
else:
    missing.append('pages/*Turbofan*.py')
for file,title,slug,icon,group in [
 ('01_Evaluacion_de_modelos.py','Benchmark y curvas','benchmark',':material/analytics:','Evaluación científica'),
 ('02_Validacion_cientifica_V31.py','Validación cruzada','validacion',':material/fact_check:','Evaluación científica'),
 ('03_Comparacion_pareada_V32.py','Comparación estadística','estadistica',':material/compare_arrows:','Evaluación científica'),
 ('04_Sensibilidad_multicriterio_V32.py','Sensibilidad multicriterio','sensibilidad',':material/tune:','Evaluación científica'),
 ('05_Optimizacion_hiperparametros_V32.py','Optimización','optimizacion',':material/settings:','Optimización y robustez'),
 ('06_Entrenamiento_multisensor_V32.py','Aumento multisensor','multisensor',':material/sensors:','Optimización y robustez'),
 ('07_Frontera_Pareto_V32.py','Frontera de Pareto','pareto',':material/scatter_plot:','Optimización y robustez'),
 ('08_Gobernanza_Modelos_V32.py','Gobernanza de modelos','gobernanza',':material/shield:','Gobernanza y evidencia'),
 ('09_Consolidacion_Cientifica_V32.py','Expediente científico','expediente',':material/folder_open:','Gobernanza y evidencia'),
]: add(group,'pages/'+file,title,slug,icon)
sections.setdefault('Gobernanza y evidencia', []).append(st.Page(render_mlflow, title='MLflow y trazabilidad', url_path='mlflow', icon=':material/science:'))
sections.setdefault('Gobernanza y evidencia', []).append(st.Page(render_reproducibilidad, title='Laboratorio de reproducibilidad', url_path='reproducibilidad', icon=':material/fact_check:'))
# La página del benchmark puede no estar instalada como wrapper en alguna versión.
if not (BASE/'pages/01_Evaluacion_de_modelos.py').is_file() and (BASE/'benchmark_app.py').is_file():
    from benchmark_app import render_benchmark
    sections.setdefault('Evaluación científica',[]).insert(0,st.Page(render_benchmark,title='Benchmark y curvas',url_path='benchmark',icon=':material/analytics:'))
    missing.remove('pages/01_Evaluacion_de_modelos.py')
page = st.navigation(sections)
st.markdown('''<style>
.block-container {padding-top: 2rem; max-width: 1500px;}
[data-testid="stSidebarNav"] {padding-top:.4rem;}
[data-testid="stMetric"] {border:1px solid rgba(127,140,160,.22); border-radius:12px; padding:12px 15px;}
h1,h2,h3 {letter-spacing:-.025em;}
</style>''', unsafe_allow_html=True)
with st.sidebar:
    st.divider()
    st.caption('RUL LAB / V3.3 · Prototipo académico')
    if missing:
        with st.expander('Módulos no encontrados'):
            for f in missing: st.code(f,language=None)
    st.caption('Sin promoción automática. Sin conexión a motores reales.')
page.run()
