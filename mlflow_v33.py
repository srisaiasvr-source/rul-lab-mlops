"""Consulta local de MLflow. No entrena, promociona, cambia alias ni ejecuta artefactos."""
from pathlib import Path
import os
import socket
from datetime import datetime, timezone
from urllib.parse import quote
import pandas as pd
import streamlit as st
from rul_v33_data import runs, ROOT, REQUIRED, load_expediente

BASE = Path(__file__).resolve().parent
URI = 'http://127.0.0.1:5000'
CONSOLIDACION = 'RUL_Lab_FD001_V32_Consolidacion'
LIMIT = 200

def connect():
    # Comprobación rápida antes de cargar MLflow. No permite destinos arbitrarios.
    with socket.create_connection(('127.0.0.1', 5000), timeout=1):
        pass
    # Limitar esperas del SDK, respetando valores explícitos del entorno.
    os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT', '8')
    os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES', '0')
    from mlflow.tracking import MlflowClient
    return MlflowClient(tracking_uri=URI)

def collect(method, limit=LIMIT, **kwargs):
    """Paginación acotada de métodos que retornan PagedList."""
    out, token, seen = [], None, set()
    while len(out) < limit:
        page = method(max_results=min(100, limit-len(out)), page_token=token, **kwargs)
        out.extend(page)
        token = getattr(page, 'token', None)
        if not token:
            return out, False
        if token in seen or not page:
            return out, True
        seen.add(token)
    return out, bool(token)

def date(ms):
    if ms is None: return '—'
    return datetime.fromtimestamp(ms/1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

def run_label(r):
    return f"{r.info.run_name or r.data.tags.get('mlflow.runName') or 'Sin nombre'} · {r.info.run_id[:8]}"

def run_url(r):
    return f'{URI}/#/experiments/{quote(str(r.info.experiment_id), safe="")}/runs/{quote(r.info.run_id,safe="")}'

def evidence_status(meta, n, remote_runs):
    """Contrasta identificadores y metadatos; no certifica los bytes remotos."""
    matching = [r for r in remote_runs if r.data.tags.get('expediente_id') == meta['id']]
    rows = []
    for r in matching:
        m,p,t = r.data.metrics,r.data.params,r.data.tags
        agrees = (r.info.status == 'FINISHED' and p.get('origen_v31') == meta['origen_v31']
                  and p.get('referencia') == meta['referencia'] and t.get('promocion_autorizada','').lower() == 'false'
                  and m.get('elegibles') == meta['elegibles'] and m.get('bloqueados') == meta['bloqueados']
                  and m.get('archivos_verificados') == n)
        rows.append({'run_id':r.info.run_id,'estado':r.info.status,'metadatos_coinciden':agrees})
    return rows

def show_table(records):
    if records:
        st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)
    else: st.info('No hay registros disponibles en esta consulta.')

def kv(values, value_label='Valor'):
    show_table([{'Clave':k,value_label:v} for k,v in sorted(values.items())])

def artifacts(client,r):
    folder = st.text_input('Carpeta de artefactos (vacío = raíz)', key='ml33_folder_'+r.info.run_id)
    if '..' in folder.split('/') or '\\' in folder or folder.startswith('/'):
        st.warning('Indica una ruta relativa dentro de los artefactos.'); return
    files = client.list_artifacts(r.info.run_id, path=folder or None)
    show_table([{'Ruta':f.path,'Tipo':'Carpeta' if f.is_dir else 'Archivo','Bytes':f.file_size} for f in files[:LIMIT]])
    if len(files)>LIMIT: st.caption(f'Se muestran los primeros {LIMIT} elementos.')
    st.caption('Para abrir o descargar el contenido, utiliza la pestaña Artifacts de MLflow. No se ejecutan archivos ni se cargan modelos en esta página.')

def local_panel(client, exps, truncated):
    st.subheader('Expediente científico V3.2')
    paths = runs(BASE,ROOT,REQUIRED)
    if not paths:
        st.info('No se encontró un expediente consolidado local.'); return
    path = st.selectbox('Expediente para cotejar',paths,format_func=lambda p:p.name,key='ml33_evidence')
    try:
        meta, _, n = load_expediente(path)
        # El verificador original comprueba todo el inventario y el ZIP.
        from consolidar_v32 import verify
        n = verify(path)
    except Exception as exc:
        st.error(f'No se pudo verificar el expediente local: {exc}'); return
    cols=st.columns(3)
    cols[0].metric('Archivos verificados',n); cols[1].metric('Elegibles',meta['elegibles']); cols[2].metric('Bloqueados',meta['bloqueados'])
    st.caption(f"Origen V3.1: {meta['origen_v31']} · Promoción autorizada: NO")
    matching_exp = next((e for e in exps if e.name == CONSOLIDACION),None)
    if client is not None and matching_exp:
        # Buscar por etiqueta exacta, sin depender de que aparezca en las primeras ejecuciones.
        if not all(c.isalnum() or c in '_-' for c in meta['id']):
            st.error('Identificador de expediente inválido.'); return
        remote,more = collect(client.search_runs,experiment_ids=[matching_exp.experiment_id],filter_string=f"tags.expediente_id = '{meta['id']}'")
        matches = evidence_status(meta,n,remote)
        if any(x['metadatos_coinciden'] for x in matches):
            st.success('Existe una ejecución FINISHED con metadatos coincidentes.')
        elif matches: st.warning('Hay registros para este expediente, pero no coinciden todos los metadatos o el estado no es FINISHED.')
        else: st.info('No se encontró una ejecución para este expediente en la consulta.')
        show_table(matches)
        if more: st.warning('Consulta limitada: podrían existir más registros.')
        st.caption('Se verifica integridad local y coincidencia de metadatos; no se verifica el contenido binario almacenado en MLflow.')
    elif client is not None:
        st.info('Experimento de consolidación no encontrado en la lista consultada.' if not truncated else 'Experimento no visible dentro del límite de consulta.')
    else: st.info('Registro en MLflow sin verificar: conexión inactiva.')
    rel=path.relative_to(BASE)
    st.markdown('**Registrar este expediente existente (CMD, sin reentrenar):**')
    st.code(f'python consolidar_v32.py --register-only "{rel}"',language='bash')
    st.caption('Ejecutar solo cuando MLflow esté activo. El script original evita repetir una ejecución FINISHED con la misma etiqueta de expediente.')

def render_mlflow():
    st.markdown('''<div style="background:linear-gradient(115deg,#101c33,#183e66);color:white;padding:25px 30px;border-radius:14px"><small>RUL LAB / MLOPS / V3.3</small><h1 style="color:white;margin:8px 0">MLflow · experimentos y trazabilidad</h1><p>Consulta de resultados, parámetros, artefactos y versiones registradas</p></div>''',unsafe_allow_html=True)
    st.caption('Modo consulta local. No promueve candidatos ni modifica el registro de modelos. Los resultados históricos y OOF deben interpretarse según sus respectivos protocolos.')
    st.code(URI,language=None)
    st.link_button('Abrir interfaz original de MLflow',URI)
    active = st.checkbox('Consultar servidor MLflow local',value=False,key='ml33_active',help='Activar únicamente cuando MLflow esté ejecutándose en la misma computadora que Streamlit. En la nube, localhost no es tu PC.')
    client=None; exps=[]; truncated=False
    if active:
        try:
            client=connect(); exps,truncated=collect(client.search_experiments)
            st.success('Servidor MLflow consultado correctamente.')
            if truncated: st.warning(f'Listado limitado a {LIMIT} experimentos.')
        except Exception as exc:
            client=None
            st.warning(f'MLflow no disponible o no accesible: {exc}')
    if client is None:
        st.info('La evidencia documental permanece disponible. Desde la nube no se puede consultar el MLflow de tu PC. Solo en tu PC, inicia el servidor original en otra ventana CMD:')
        st.code('cd /d %USERPROFILE%\nset MLFLOW_ALLOW_FILE_STORE=true\npython -m mlflow ui --backend-store-uri "%USERPROFILE%/mlruns" --port 5000',language='bash')
        local_panel(None,[],False); return
    section = st.radio('Consultar', ['Experimentos y ejecuciones','Expediente y registro','Model Registry'],horizontal=True,key='ml33_section')
    if section == 'Expediente y registro':
        try: local_panel(client,exps,truncated)
        except Exception as exc: st.warning(f'No se pudo completar la consulta remota: {exc}')
        return
    if section == 'Model Registry':
        try:
            models, more=collect(client.search_registered_models)
            show_table([{'Modelo':m.name,'Alias':str(getattr(m,'aliases',{})), 'Última actualización':date(m.last_updated_timestamp)} for m in models])
            if more: st.warning('Listado de modelos limitado.')
            if models:
                model=st.selectbox('Modelo registrado',models,format_func=lambda m:m.name,key='ml33_registry_model')
                # Obtener por nombre con filtro escapado. Si falla, se conserva la vista local.
                safe=model.name.replace('\\','\\\\').replace("'", "\\'")
                versions, more=collect(client.search_model_versions,filter_string=f"name = '{safe}'")
                show_table([{'Versión':v.version,'Estado':v.status,'Run ID':v.run_id,'Alias':str(getattr(v,'aliases',[])),'Creado':date(v.creation_timestamp)} for v in versions])
                if more: st.warning('Listado de versiones limitado.')
            st.caption('Un modelo registrado o con alias no equivale a autorización de promoción ni certificación aeronáutica.')
        except Exception as exc: st.warning(f'Model Registry no disponible: {exc}')
        return
    if not exps: st.info('No hay experimentos activos.'); return
    exps=sorted(exps,key=lambda e:(not e.name.startswith('RUL_Lab'),e.name))
    exp=st.selectbox('Experimento',exps,format_func=lambda e:e.name,key='ml33_experiment')
    try: rr,more=collect(client.search_runs,experiment_ids=[exp.experiment_id],order_by=['attributes.start_time DESC'])
    except Exception as exc: st.warning(f'No se pudieron consultar las ejecuciones: {exc}'); return
    st.metric('Ejecuciones consultadas',len(rr)); st.caption('Se muestran hasta 200 ejecuciones activas del experimento seleccionado.')
    if more: st.warning('Hay más ejecuciones que las incluidas en esta vista.')
    show_table([{'Ejecución':run_label(r),'Estado':r.info.status,'Inicio':date(r.info.start_time),'Run ID':r.info.run_id} for r in rr])
    if not rr: return
    selected=st.multiselect('Comparar ejecuciones del mismo protocolo',rr,format_func=run_label,key='ml33_compare_'+exp.experiment_id)
    if selected:
        common=set.intersection(*(set(r.data.metrics) for r in selected))
        if not common: st.info('No existen claves de métricas comunes.')
        else:
            metric=st.selectbox('Métrica común',sorted(common),key='ml33_compare_metric_'+exp.experiment_id)
            comparison=pd.DataFrame([{'Ejecución':run_label(r),'Valor':r.data.metrics[metric]} for r in selected]); show_table(comparison.to_dict('records')); st.bar_chart(comparison.set_index('Ejecución'))
            st.caption('La coincidencia de nombres de métricas no garantiza comparabilidad. Confirma dataset, conjunto y protocolo antes de interpretar el gráfico.')
    r=st.selectbox('Inspeccionar ejecución',rr,format_func=run_label,key='ml33_run_'+exp.experiment_id)
    st.link_button('Abrir ejecución en MLflow',run_url(r))
    detail=st.radio('Detalle',['Métricas','Parámetros','Etiquetas','Artefactos','Historial de métrica'],horizontal=True,key='ml33_detail')
    try:
        if detail=='Métricas': kv(r.data.metrics)
        elif detail=='Parámetros': kv(r.data.params)
        elif detail=='Etiquetas': kv(r.data.tags)
        elif detail=='Artefactos': artifacts(client,r)
        elif r.data.metrics:
            key=st.selectbox('Métrica',sorted(r.data.metrics),key='ml33_history_'+r.info.run_id)
            hist=client.get_metric_history(r.info.run_id,key)
            data=pd.DataFrame([{'Paso':m.step,'Valor':m.value,'Fecha UTC':date(m.timestamp)} for m in hist])
            if not data.empty:
                st.dataframe(data,hide_index=True,use_container_width=True)
                if len(data)>1: st.line_chart(data.groupby('Paso',as_index=True)['Valor'].last().sort_index())
                else: st.info('Solo hay un valor registrado; no existe una curva temporal.')
            st.caption('Historial de valores registrados en MLflow; no es necesariamente una curva de aprendizaje.')
        else: st.info('No hay métricas registradas.')
    except Exception as exc: st.warning(f'No se pudo consultar este detalle: {exc}')
