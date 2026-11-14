from pathlib import Path
import json
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Turbofán | RUL FD001', layout='wide')

def cargar(nombre):
    ruta = BASE / nombre
    if not ruta.exists():
        return None
    try:
        return json.loads(ruta.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None

drift = cargar('evidencia_drift_automatico.json')
gobernanza = cargar('gobernanza_dinamica_v2.json')
explicabilidad = cargar('evidencia_explicabilidad_v2.json')

st.title('Motor turbofán | Monitoreo MLOps FD001')
st.caption('Visualización conceptual del motor; los sensores C-MAPSS se muestran en un panel lógico, no como ubicaciones físicas verificadas.')

svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 330" role="img" aria-label="Esquema conceptual de motor turbofán">
<defs><linearGradient id="metal" x2="0" y2="1"><stop stop-color="#dbeafe"/><stop offset="0.55" stop-color="#64748b"/><stop offset="1" stop-color="#1e293b"/></linearGradient></defs>
<rect width="960" height="330" rx="20" fill="#0f172a"/>
<path d="M90 88 Q280 40 680 90 L845 135 L845 205 L680 240 Q280 290 90 242Z" fill="url(#metal)" stroke="#cbd5e1" stroke-width="4"/>
<path d="M135 112 L735 133 L815 157 L815 185 L735 205 L135 218Z" fill="#172554" stroke="#93c5fd" stroke-width="2"/>
<path d="M165 164 L810 164" stroke="#fbbf24" stroke-width="8"/>
<g stroke="#93c5fd" stroke-width="9" stroke-linecap="round"><path d="M175 164 L120 104 M175 164 L120 224 M175 164 L175 92 M175 164 L175 235 M175 164 L225 112 M175 164 L225 215"/></g>
<g stroke="#67e8f9" stroke-width="8"><path d="M330 124 L350 200 M355 124 L375 200 M380 124 L400 200"/></g>
<path d="M480 130 L600 130 L625 164 L600 199 L480 199 L450 164Z" fill="#f97316" opacity=".75"/>
<g stroke="#fcd34d" stroke-width="8"><path d="M670 132 L650 198 M695 132 L675 198 M720 132 L700 198"/></g>
<g fill="#f8fafc" font-family="Arial" font-size="19" text-anchor="middle"><text x="175" y="55">Ventilador</text><text x="365" y="55">Compresor</text><text x="540" y="55">Combustión</text><text x="690" y="55">Turbina</text><text x="815" y="275">Escape</text></g>
<text x="480" y="310" text-anchor="middle" fill="#94a3b8" font-family="Arial" font-size="14">Esquema ilustrativo, no a escala ni representación del motor exacto de NASA FD001</text>
</svg>'''
components.html(svg, height=340)

st.subheader('Sensores del experimento de perturbación')
sensores = ['sensor_4', 'sensor_14', 'sensor_12', 'sensor_9', 'sensor_11']
sensor = st.selectbox('Selecciona un sensor', sensores)

# Los esquemas de JSON pueden variar entre versiones: no se fabrican valores ausentes.
def buscar_registro(obj, nombre):
    if isinstance(obj, list):
        for x in obj:
            if isinstance(x, dict) and x.get('sensor') == nombre:
                return x
            r = buscar_registro(x, nombre)
            if r is not None:
                return r
    elif isinstance(obj, dict):
        if obj.get('sensor') == nombre:
            return obj
        for x in obj.values():
            r = buscar_registro(x, nombre)
            if r is not None:
                return r
    return None

registro = buscar_registro(drift, sensor) if drift is not None else None
if registro is None:
    st.warning('No se encontró el registro del sensor. Verifica evidencia_drift_automatico.json en la carpeta del proyecto.')
else:
    c1, c2, c3, c4 = st.columns(4)
    ks = registro.get('ks_perturbado')
    rmse = registro.get('rmse_perturbado')
    variacion = registro.get('variacion_rmse_pct', registro.get('variacion_rmse', registro.get('variacion')))
    estado = registro.get('estado', 'No disponible')
    c1.metric('KS perturbado', f'{ks:.4f}' if isinstance(ks, (float, int)) else 'Ver JSON')
    c2.metric('RMSE perturbado', f'{rmse:.4f}' if isinstance(rmse, (float, int)) else 'Ver JSON')
    c3.metric('Variación RMSE', f'{variacion:+.2f} %' if isinstance(variacion, (float, int)) else 'Ver JSON')
    c4.metric('Estado', str(estado))
    with st.expander('Evidencia completa del sensor'):
        st.json(registro)

st.subheader('Gobernanza dinámica')
if gobernanza is None:
    st.warning('No se encontró gobernanza_dinamica_v2.json.')
else:
    st.json(gobernanza, expanded=False)

st.subheader('Explicabilidad SHAP')
if explicabilidad is not None:
    st.json(explicabilidad, expanded=False)
for nombre, titulo in [
    ('01_shap_bar_global_v2.png', 'Importancia global SHAP'),
    ('02_shap_beeswarm_global_v2.png', 'Distribución global SHAP'),
    ('03_shap_waterfall_motor50_v2.png', 'Explicación local: motor 50'),
]:
    ruta = BASE / 'evidencias_shap_v2' / nombre
    if ruta.exists():
        with st.expander(titulo):
            st.image(str(ruta), use_container_width=True)

st.info('Las perturbaciones son simuladas y el resultado no constituye diagnóstico físico ni monitoreo en tiempo real.')
