from pathlib import Path
import json
import html
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Turbofán interactivo | RUL FD001", layout="wide")


def cargar(nombre):
    ruta = BASE / nombre
    if not ruta.exists():
        return None
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None


def buscar_registro(obj, nombre):
    if isinstance(obj, dict):
        if obj.get("sensor") == nombre:
            return obj
        for valor in obj.values():
            encontrado = buscar_registro(valor, nombre)
            if encontrado is not None:
                return encontrado
    elif isinstance(obj, list):
        for valor in obj:
            encontrado = buscar_registro(valor, nombre)
            if encontrado is not None:
                return encontrado
    return None


def primer_valor(registro, *claves):
    for clave in claves:
        if clave in registro and registro[clave] is not None:
            return registro[clave]
    return None


drift = cargar("evidencia_drift_automatico.json")
gobernanza = cargar("gobernanza_dinamica_v2.json")
explicabilidad = cargar("evidencia_explicabilidad_v2.json")
sensores = ["sensor_4", "sensor_14", "sensor_12", "sensor_9", "sensor_11"]
registros = {}
for sensor in sensores:
    r = buscar_registro(drift, sensor) if drift is not None else None
    if r:
        registros[sensor] = {
            "ks": primer_valor(r, "ks_perturbado"),
            "rmse": primer_valor(r, "rmse_perturbado"),
            "variacion": primer_valor(r, "variacion_rmse_pct", "variacion_rmse", "variacion"),
            "estado": r.get("estado", "SIN DATOS"),
            "intensidad": r.get("intensidad"),
        }

st.title("Motor turbofán | Laboratorio MLOps FD001")
st.caption("Visualizador conceptual interactivo basado en evidencias experimentales locales. Los marcadores representan sensores lógicos, no posiciones físicas verificadas.")

# JSON se incorpora como datos (no como código JavaScript). Escapamos '<' para evitar cierre accidental de script.
datos_json = json.dumps(registros, ensure_ascii=False).replace("<", "\\u003c")

pagina = r'''<!doctype html><html lang="es"><head><meta charset="utf-8"/>
<style>
*{box-sizing:border-box}html,body{margin:0;background:transparent;font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#e2e8f0}
.shell{background:#0b1427;border:1px solid #273852;border-radius:20px;padding:20px;overflow:hidden}
.header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px}
.kicker{font-size:12px;letter-spacing:1.4px;color:#93c5fd;font-weight:800}.hint{font-size:12px;color:#94a3b8}
.motor{width:100%;height:auto;display:block;max-height:385px}
.station{font-size:17px;fill:#e2e8f0;text-anchor:middle;font-weight:650}.sub{font-size:12px;fill:#94a3b8;text-anchor:middle}
.sensores{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px;margin:10px 0 15px}
.sensor{background:#16243a;color:#e2e8f0;border:1px solid #33465f;border-radius:10px;padding:10px 6px;cursor:pointer;font-size:13px;font-weight:700}
.sensor:hover,.sensor:focus-visible{border-color:#38bdf8;outline:none}.sensor.active{background:#164e63;border-color:#67e8f9;color:#fff}
.sensor.critico{border-bottom:3px solid #fb7185}.sensor.advertencia{border-bottom:3px solid #fbbf24}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.metric{background:#111f34;border:1px solid #263b56;border-radius:12px;padding:14px;min-height:92px}
.label{color:#94a3b8;font-size:12px;margin-bottom:8px}.value{font-size:clamp(17px,2.2vw,27px);font-weight:800;font-variant-numeric:tabular-nums}
.value.warn{color:#fbbf24}.value.danger{color:#fb7185}.value.ok{color:#4ade80}
.footer{font-size:12px;color:#a5b4c8;margin-top:14px;line-height:1.5}
.pin{cursor:pointer;outline:none}.pin circle{stroke:#e2e8f0;stroke-width:2.5;fill:#1e3a5f}.pin text{font-size:13px;font-weight:800;fill:white;text-anchor:middle;pointer-events:none}.pin.active circle{fill:#0891b2;stroke:#67e8f9;stroke-width:4}.pin:hover circle,.pin:focus-visible circle{stroke:#f8fafc;stroke-width:4}
.pin.critico circle{fill:#9f1239}.pin.advertencia circle{fill:#92400e}
@media(max-width:700px){.shell{padding:12px}.sensores{grid-template-columns:repeat(3,minmax(0,1fr))}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric{padding:10px;min-height:80px}.station{font-size:19px}}
</style></head><body><div class="shell">
<div class="header"><div class="kicker">NASA C-MAPSS · FD001 · RANDOM FOREST V2</div><div class="hint">Haz clic en un marcador o en un sensor</div></div>
<svg class="motor" viewBox="0 0 1100 370" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Motor turbofán conceptual con cinco marcadores lógicos interactivos">
<defs>
<linearGradient id="shell" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#e2e8f0"/><stop offset=".42" stop-color="#94a3b8"/><stop offset="1" stop-color="#334155"/></linearGradient>
<linearGradient id="core" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#193554"/><stop offset="1" stop-color="#0f172a"/></linearGradient>
<linearGradient id="flame" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#fbbf24"/><stop offset="1" stop-color="#f97316"/></linearGradient>
</defs>
<rect width="1100" height="370" rx="16" fill="#0f172a"/>
<g opacity=".13" stroke="#94a3b8"><path d="M0 70H1100M0 140H1100M0 210H1100M0 280H1100M100 0V370M250 0V370M400 0V370M550 0V370M700 0V370M850 0V370M1000 0V370"/></g>
<!-- Vista lateral conceptual del motor, completa dentro del viewBox -->
<path d="M95 117 Q340 62 780 106 L1000 162 L1000 213 L780 257 Q350 310 95 255Z" fill="url(#shell)" stroke="#cbd5e1" stroke-width="3"/>
<path d="M125 142 Q370 117 775 148 L967 178 L967 201 L775 227 Q370 252 125 229Z" fill="url(#core)" stroke="#93c5fd" stroke-width="2"/>
<path d="M160 186H970" stroke="#fbbf24" stroke-width="7" stroke-linecap="round"/>
<g stroke="#7dd3fc" stroke-width="10" stroke-linecap="round"><path d="M205 185L140 122M205 185L140 249M205 185L205 112M205 185L205 259M205 185L263 131M205 185L263 240"/></g>
<g stroke="#22d3ee" stroke-width="10"><path d="M350 146L373 224M381 145L404 225M412 146L435 225M443 148L466 224"/></g>
<path d="M520 150L635 151L665 185L635 220L520 220L492 185Z" fill="url(#flame)" opacity=".88" stroke="#fed7aa" stroke-width="2"/>
<g stroke="#fde68a" stroke-width="9"><path d="M708 153L684 219M742 155L718 218M776 157L752 214"/></g>
<path d="M810 166L960 180L960 197L810 207" fill="#475569" opacity=".8"/>
<g><text class="station" x="205" y="47">Ventilador</text><text class="station" x="410" y="47">Compresor</text><text class="station" x="575" y="47">Combustión</text><text class="station" x="742" y="47">Turbina</text><text class="station" x="928" y="47">Escape</text></g>
<!-- Marcadores ubicados en una franja lógica, no en componentes físicos -->
<path d="M235 298H865" stroke="#64748b" stroke-dasharray="6 6"/>
<text class="sub" x="550" y="346">Sensores representados en posiciones esquemáticas, NO ubicaciones reales de FD001</text>
<g id="pins">
<g class="pin" data-sensor="sensor_4" tabindex="0" role="button" aria-label="Seleccionar sensor 4" transform="translate(260 299)"><circle r="23"/><text y="5">S4</text></g>
<g class="pin" data-sensor="sensor_14" tabindex="0" role="button" aria-label="Seleccionar sensor 14" transform="translate(400 299)"><circle r="23"/><text y="5">S14</text></g>
<g class="pin" data-sensor="sensor_12" tabindex="0" role="button" aria-label="Seleccionar sensor 12" transform="translate(540 299)"><circle r="23"/><text y="5">S12</text></g>
<g class="pin" data-sensor="sensor_9" tabindex="0" role="button" aria-label="Seleccionar sensor 9" transform="translate(680 299)"><circle r="23"/><text y="5">S9</text></g>
<g class="pin" data-sensor="sensor_11" tabindex="0" role="button" aria-label="Seleccionar sensor 11" transform="translate(820 299)"><circle r="23"/><text y="5">S11</text></g>
</g></svg>
<div class="sensores" id="buttons"></div>
<div class="metrics"><div class="metric"><div class="label">KS perturbado</div><div class="value" id="ks">—</div></div><div class="metric"><div class="label">RMSE perturbado</div><div class="value" id="rmse">—</div></div><div class="metric"><div class="label">Variación del RMSE</div><div class="value" id="variation">—</div></div><div class="metric"><div class="label">Estado experimental</div><div class="value" id="state">—</div></div></div>
<div class="footer" id="foot">Selecciona un sensor para explorar las evidencias del experimento.</div>
</div><script id="data" type="application/json">__DATA__</script><script>
const records=JSON.parse(document.getElementById('data').textContent);
const sensors=['sensor_4','sensor_14','sensor_12','sensor_9','sensor_11'];
const buttons=document.getElementById('buttons');
const fmt=(x,d=4)=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(d):'Sin dato';
const cls=(estado)=>String(estado||'').toUpperCase()==='CRITICO'?'critico':String(estado||'').toUpperCase()==='ADVERTENCIA'?'advertencia':'';
for(const s of sensors){
 const b=document.createElement('button');b.className='sensor '+cls(records[s]?.estado);b.textContent=s.replace('_',' ').toUpperCase();b.dataset.sensor=s;b.onclick=()=>select(s);buttons.appendChild(b);
 const p=document.querySelector('.pin[data-sensor="'+s+'"]');p.classList.add(cls(records[s]?.estado));p.addEventListener('click',()=>select(s));p.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(s)}});
}
function select(s){
 for(const e of document.querySelectorAll('[data-sensor]'))e.classList.toggle('active',e.dataset.sensor===s);
 const r=records[s];
 document.getElementById('ks').textContent=r?fmt(r.ks):'Sin dato';
 document.getElementById('rmse').textContent=r?fmt(r.rmse):'Sin dato';
 document.getElementById('variation').textContent=r&&typeof r.variacion==='number'?(r.variacion>0?'+':'')+r.variacion.toFixed(2)+' %':'Sin dato';
 const state=document.getElementById('state');state.textContent=r?.estado||'SIN DATOS';state.className='value '+(cls(r?.estado)==='critico'?'danger':cls(r?.estado)==='advertencia'?'warn':'ok');
 document.getElementById('foot').textContent=r?'Escenario simulado: '+s+' · Intensidad: '+(r.intensidad===null||r.intensidad===undefined?'sin dato':r.intensidad+' desviación(es) estándar')+' · No es telemetría en tiempo real.':'No existe registro para '+s+' en evidencia_drift_automatico.json.';
}
select('sensor_14');
</script></body></html>'''.replace('__DATA__', datos_json)

components.html(pagina, height=660, scrolling=False)

st.subheader("Gobernanza dinámica")
if gobernanza is None:
    st.warning("No se encontró gobernanza_dinamica_v2.json en esta carpeta.")
else:
    # El JSON original queda disponible sin asumir una estructura fija.
    st.json(gobernanza, expanded=False)

st.subheader("Explicabilidad SHAP")
if explicabilidad is not None:
    with st.expander("Evidencia de explicabilidad (JSON)"):
        st.json(explicabilidad)
for nombre, titulo in [
    ("01_shap_bar_global_v2.png", "Importancia global SHAP"),
    ("02_shap_beeswarm_global_v2.png", "Distribución global SHAP"),
    ("03_shap_waterfall_motor50_v2.png", "Explicación local: motor 50"),
]:
    ruta = BASE / "evidencias_shap_v2" / nombre
    if ruta.exists():
        with st.expander(titulo):
            st.image(str(ruta), use_container_width=True)

st.info("Los cambios de sensores son perturbaciones simuladas. La figura no representa ubicaciones físicas exactas, un gemelo digital validado ni monitoreo en tiempo real.")
