from pathlib import Path
import json
import html
import joblib
import warnings
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import altair as alt
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="Turbofán interactivo | RUL FD001", layout="wide")

if st.sidebar.button("← Volver a RUL Lab", use_container_width=True):
    st.switch_page("app.py")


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

st.title("Motor turbofán | Laboratorio MLOps FD001 · V4.1")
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

# Evolución de RUL basada en observaciones reales del conjunto de test FD001.
# Los valores intermedios de RUL de referencia se derivan del RUL final oficial.
@st.cache_resource(show_spinner="Cargando Random Forest V2...")
def cargar_modelo_v2():
    from descargar_modelo import asegurar_modelo_v2
    ruta = asegurar_modelo_v2()
    return joblib.load(ruta)


@st.cache_data(show_spinner="Leyendo datos NASA FD001...")
def cargar_test_fd001():
    columnas = (["motor", "ciclo"] + [f"setting_{i}" for i in range(1, 4)]
                + [f"sensor_{i}" for i in range(1, 22)])
    df = pd.read_csv(BASE / "test_FD001.txt", sep=r"\s+", header=None)
    if df.shape[1] != 26:
        raise ValueError(f"Se esperaban 26 columnas FD001 y se encontraron {df.shape[1]}.")
    df.columns = columnas
    df = df.rename(columns={"setting_1": "op_setting_1", "setting_2": "op_setting_2", "setting_3": "op_setting_3"})
    return df


@st.cache_data(show_spinner=False)
def cargar_rul_oficial():
    ruta = BASE / "RUL_FD001.txt"
    datos = pd.read_csv(ruta, sep=r"\s+", header=None).iloc[:, 0]
    return datos.to_numpy(dtype=float)


@st.cache_data(show_spinner="Calculando predicciones del motor...")
def predecir_motor_v2(motor_id, _modelo, datos, columnas_features):
    df = datos.loc[datos["motor"] == motor_id].sort_values("ciclo").copy()
    faltantes = [c for c in columnas_features if c not in df.columns]
    if faltantes:
        raise ValueError(f"Variables faltantes en FD001: {faltantes}")
    X = df[list(columnas_features)]
    # Usamos DataFrame con nombres, tal como durante el entrenamiento.
    pred = np.asarray(_modelo.predict(X), dtype=float)
    return df["ciclo"].to_numpy(dtype=int), pred


@st.cache_data(show_spinner=False)
def explicar_ciclo_shap(motor_id, ciclo, _modelo, datos, columnas_features, version_modelo):
    """Devuelve valor base, contribuciones y sensores de una única observación."""
    import shap

    fila = datos.loc[
        (datos["motor"] == motor_id) & (datos["ciclo"] == ciclo),
        list(columnas_features),
    ]
    if len(fila) != 1:
        raise ValueError("No existe una única fila para ese motor y ciclo.")
    explicador = shap.TreeExplainer(_modelo)
    valores = np.asarray(explicador.shap_values(fila), dtype=float).reshape(-1)
    base = float(np.asarray(explicador.expected_value).reshape(-1)[0])
    if valores.size != len(columnas_features):
        raise ValueError("La cantidad de aportes SHAP no coincide con las variables.")
    return base, valores, fila.iloc[0].to_numpy(dtype=float)


st.subheader("Evolución de vida útil restante (RUL) · NASA FD001")
st.caption("Predicciones del modelo V2 sobre los ciclos observados del test oficial. "
           "La referencia de RUL en ciclos anteriores se deriva del valor oficial del último ciclo; "
           "no es telemetría en tiempo real.")

from descargar_modelo import asegurar_modelo_v2

try:
    asegurar_modelo_v2()
except Exception as e:
    st.error(f"No se pudo descargar el modelo V2: {e}")

rutas_necesarias = [BASE / "test_FD001.txt", BASE / "RUL_FD001.txt",
                    BASE / "modelos" / "modelo_rul_fd001_v2.pkl"]
no_encontrados = [str(r.relative_to(BASE)) for r in rutas_necesarias if not r.exists()]
if no_encontrados:
    st.warning("No se puede mostrar la evolución RUL. Faltan: " + ", ".join(no_encontrados))
else:
    try:
        datos_test = cargar_test_fd001()
        rul_final = cargar_rul_oficial()
        with warnings.catch_warnings(record=True) as advertencias:
            warnings.simplefilter("always")
            modelo_v2 = cargar_modelo_v2()
        if advertencias:
            st.warning("El modelo emitió advertencias al cargarse. Revisa su versión de scikit-learn.")
        ids = sorted(int(x) for x in datos_test["motor"].unique())
        if len(rul_final) != len(ids):
            raise ValueError("La cantidad de motores no coincide con RUL_FD001.txt")
        motor_elegido = st.selectbox("Motor de prueba", ids,
                                    index=ids.index(50) if 50 in ids else 0,
                                    key="motor_rul_v4")
        features = list(getattr(modelo_v2, "feature_names_in_", []))
        if not features:
            archivo_features = BASE / "modelos" / "features_fd001_v2.pkl"
            if not archivo_features.exists():
                raise ValueError("No se encuentran nombres de variables del modelo V2.")
            features = list(joblib.load(archivo_features))
        ciclos, predicciones = predecir_motor_v2(motor_elegido, modelo_v2, datos_test, tuple(features))
        idx_motor = ids.index(motor_elegido)
        # El archivo RUL_FD001.txt informa el RUL al final de la serie observada.
        # La referencia anterior es RUL_final + (ciclo_final - ciclo_actual).
        referencia_rul = rul_final[idx_motor] + (ciclos[-1] - ciclos)
        # El entrenamiento V2 utilizó un tope de RUL de 125.
        referencia_cap = np.minimum(referencia_rul, 125.0)
        @st.fragment(run_every="400ms")
        def simulador_rul():
            """Actualiza solo el simulador durante la reproducción; no reentrena modelos."""
            clave_ciclo = f"ciclo_rul_v4_{motor_elegido}"
            clave_play = f"reproduccion_v4_{motor_elegido}"
            clave_tiempo = f"ultimo_tick_v4_{motor_elegido}"
            minimo, maximo = int(ciclos[0]), int(ciclos[-1])
            st.session_state.setdefault(clave_ciclo, minimo)
            st.session_state.setdefault(clave_play, False)
            st.session_state.setdefault(clave_tiempo, time.monotonic())

            velocidad = st.select_slider(
                "Velocidad de la simulación",
                options=[1, 2, 4, 8], value=2,
                format_func=lambda n: f"{n} ciclos/segundo",
                key=f"velocidad_v4_{motor_elegido}",
            )
            ahora = time.monotonic()
            if st.session_state[clave_play]:
                avance = int((ahora - st.session_state[clave_tiempo]) * velocidad)
                if avance > 0:
                    st.session_state[clave_ciclo] = min(maximo, st.session_state[clave_ciclo] + avance)
                    st.session_state[clave_tiempo] = ahora
                if st.session_state[clave_ciclo] >= maximo:
                    st.session_state[clave_play] = False

            b1, b2, b3 = st.columns(3)
            if b1.button("▶ Reproducir", key=f"play_v4_{motor_elegido}",
                         disabled=st.session_state[clave_play]):
                if st.session_state[clave_ciclo] >= maximo:
                    st.session_state[clave_ciclo] = minimo
                st.session_state[clave_play] = True
                st.session_state[clave_tiempo] = time.monotonic()
                st.rerun(scope="fragment")
            if b2.button("⏸ Pausar", key=f"pause_v4_{motor_elegido}",
                         disabled=not st.session_state[clave_play]):
                st.session_state[clave_play] = False
                st.rerun(scope="fragment")
            if b3.button("↩ Reiniciar", key=f"reset_v4_{motor_elegido}"):
                st.session_state[clave_play] = False
                st.session_state[clave_ciclo] = minimo
                st.session_state[clave_tiempo] = time.monotonic()
                st.rerun(scope="fragment")

            ciclo_elegido = st.slider("Ciclo observado", minimo, maximo, key=clave_ciclo)
            posicion = int(np.where(ciclos == ciclo_elegido)[0][0])
            observado = float(predicciones[posicion])
            referencia = float(referencia_cap[posicion])
            error = abs(observado - referencia)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Ciclo", f"{ciclo_elegido}/{maximo}")
            m2.metric("RUL predicho V2", f"{observado:.2f}")
            m3.metric("RUL referencia (≤125)", f"{referencia:.0f}")
            m4.metric("Error absoluto", f"{error:.2f}")
            st.progress((ciclo_elegido - minimo + 1) / (maximo - minimo + 1))

            # Semáforo didáctico por RUL estimado, no diagnóstico aeronáutico.
            if observado < 30:
                st.error("🔴 RUL estimado < 30 ciclos: umbral ilustrativo de atención.")
            elif observado < 60:
                st.warning("🟡 RUL estimado entre 30 y 60 ciclos: umbral ilustrativo de seguimiento.")
            else:
                st.success("🟢 RUL estimado ≥ 60 ciclos: umbral ilustrativo.")

            grafico = pd.DataFrame({
                "Ciclo": ciclos.astype(int),
                "RUL predicho (V2)": predicciones,
                "RUL referencia (tope 125)": referencia_cap,
            })
            series = grafico.melt(id_vars="Ciclo", var_name="Serie", value_name="RUL")
            escala_x = alt.Scale(domain=[minimo, maximo], nice=False)
            lineas = alt.Chart(series).mark_line(strokeWidth=2).encode(
                x=alt.X("Ciclo:Q", scale=escala_x, title="Ciclo observado", axis=alt.Axis(format="d")),
                y=alt.Y("RUL:Q", title="Vida útil restante (ciclos)", scale=alt.Scale(zero=False)),
                color=alt.Color("Serie:N", title="Serie"),
                tooltip=[alt.Tooltip("Ciclo:Q", format="d"), "Serie:N", alt.Tooltip("RUL:Q", format=".2f")],
            )
            marcador = alt.Chart(pd.DataFrame({"Ciclo": [ciclo_elegido]})).mark_rule(
                color="#ef4444", strokeDash=[6, 4], strokeWidth=2
            ).encode(x=alt.X("Ciclo:Q", scale=escala_x))
            punto = alt.Chart(pd.DataFrame({"Ciclo": [ciclo_elegido], "RUL": [observado]})).mark_circle(
                color="#ef4444", size=110
            ).encode(x=alt.X("Ciclo:Q", scale=escala_x), y="RUL:Q")
            st.altair_chart((lineas + marcador + punto).properties(height=350),
                            use_container_width=True)
            st.caption("Marcador rojo: ciclo reproducido. Se muestran todos los ciclos observados, "
                       "incluidos los futuros respecto al marcador, para comparar la trayectoria.")
            st.caption("El RUL oficial se proporciona solo para el último ciclo observado. "
                       "Los puntos anteriores se derivan por conteo de ciclos y se truncan a 125.")
            if motor_elegido == 50:
                if ciclo_elegido == maximo:
                    st.info("Motor 50, ciclo 74: corresponde a la explicación SHAP guardada. "
                            "Predicción esperada aproximada: 108.1981 ciclos.")
                else:
                    st.info("La explicación SHAP guardada corresponde al ciclo 74 del motor 50, "
                            "no al ciclo reproducido actualmente.")

            st.divider()
            st.subheader("¿Por qué el modelo predijo este RUL? · SHAP dinámico")
            st.caption("La explicación se calcula para el motor y el ciclo seleccionados. "
                       "Durante la reproducción no se recalcula automáticamente: "
                       "pulsa el botón cuando quieras analizar un ciclo concreto.")
            clave_exp = f"shap_ultimo_ciclo_v4_{motor_elegido}"
            if st.button("🔍 Explicar este ciclo con SHAP",
                         key=f"explicar_shap_v4_{motor_elegido}"):
                st.session_state[clave_play] = False
                st.session_state[clave_exp] = ciclo_elegido

            if st.session_state.get(clave_exp) == ciclo_elegido:
                try:
                    with st.spinner("Calculando aportes SHAP de los sensores..."):
                        base_shap, aportes_shap, datos_sensor = explicar_ciclo_shap(
                            motor_elegido, ciclo_elegido, modelo_v2,
                            datos_test, tuple(features),
                            (BASE / "modelos" / "modelo_rul_fd001_v2.pkl").stat().st_mtime_ns,
                        )
                    reconstruida = base_shap + float(aportes_shap.sum())
                    diferencia = abs(reconstruida - observado)
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Valor base SHAP", f"{base_shap:.4f}")
                    s2.metric("Suma de aportes", f"{float(aportes_shap.sum()):+.4f}")
                    s3.metric("Predicción reconstruida", f"{reconstruida:.4f}")
                    if np.isclose(reconstruida, observado, atol=1e-5, rtol=1e-7):
                        st.success(f"Reconstrucción SHAP correcta (diferencia: {diferencia:.2e}).")
                    else:
                        st.error(f"SHAP no reconstruye la predicción: diferencia {diferencia:.4f}.")

                    import shap
                    explicacion = shap.Explanation(
                        values=aportes_shap,
                        base_values=base_shap,
                        data=datos_sensor,
                        feature_names=list(features),
                    )
                    fig = plt.figure(figsize=(10, 7))
                    try:
                        shap.plots.waterfall(explicacion, max_display=12, show=False)
                        st.pyplot(plt.gcf(), clear_figure=True)
                    finally:
                        plt.close("all")
                    detalle = pd.DataFrame({
                        "Variable": list(features),
                        "Valor sensor": datos_sensor,
                        "Aporte SHAP": aportes_shap,
                    })
                    detalle["Impacto absoluto"] = detalle["Aporte SHAP"].abs()
                    st.dataframe(
                        detalle.sort_values("Impacto absoluto", ascending=False),
                        use_container_width=True, hide_index=True,
                    )
                    st.caption("Un aporte SHAP positivo incrementa la predicción de RUL "
                               "respecto al valor base; uno negativo la reduce. "
                               "No implica causalidad ni ubicación física del sensor.")
                except Exception as exc:
                    st.error(f"No se pudo calcular SHAP para este ciclo: {exc}")
            else:
                st.info("Selecciona un ciclo y pulsa «Explicar este ciclo con SHAP».")

        simulador_rul()
    except Exception as exc:
        st.error(f"No fue posible calcular la evolución RUL: {exc}")
        st.caption("Comprueba el archivo del modelo, las variables de entrada y los datos FD001.")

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


