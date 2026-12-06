"""Lectura y registro documental de una réplica existente. No ejecuta entrenamientos."""
from pathlib import Path
import argparse, hashlib, json, math, os, socket
import pandas as pd

BASE = Path(__file__).resolve().parent
URI = 'http://127.0.0.1:5000'
EXPERIMENT = 'RUL_Lab_FD001_Reproducibilidad_V33'
ATOL = 1e-6
# Contrato de salida del script reproducir_desde_cero.py distribuido anteriormente.
EXPECTED = {
'0': ['ranking.csv','metricas_folds.csv','predicciones_oof.csv','drift_agrupado.csv','intervalos.csv','diferencias_pareadas.csv','Particiones por motor'],
'1': ['comparaciones.csv'],
'2': ['frecuencias.csv','escenarios.csv'],
'3': ['resumen.csv','comparacion_base_optimizado.csv','selecciones.csv','metricas_folds.csv','busqueda_interna.csv','predicciones_oof.csv','Particiones por motor'],
'4': ['ranking.csv','metricas_folds.csv','predicciones_oof.csv','drift_agrupado.csv','comparacion_pareada.csv','Particiones por motor'],
'5': ['fronteras.csv','dominancias.csv'],
'6': ['decisiones.csv','controles.csv'],
'7': ['decisiones.csv','Decision de cierre'],
'historico': ['metricas.csv','predicciones.csv','curvas_aprendizaje.csv','drift.csv','Particion 80/20']}
STATES = ['EXACTO','TOLERANCIA','DIFERENTE','NO_VERIFICADO']

def sha(b): return hashlib.sha256(b).hexdigest()

def load(workspace):
    w=Path(workspace)
    raw=(w/'comparacion_reproducibilidad.csv').read_bytes()
    meta_raw=(w/'reproduccion.json').read_bytes()
    meta=json.loads(meta_raw.decode('utf-8-sig'))
    from io import BytesIO
    d=pd.read_csv(BytesIO(raw),dtype={'etapa':str,'tabla':str,'estado':str},encoding='utf-8-sig')
    if not {'etapa','tabla','estado'}.issubset(d): raise ValueError('Faltan columnas obligatorias.')
    if d[['etapa','tabla','estado']].isna().any().any() or d.duplicated(['etapa','tabla']).any(): raise ValueError('Filas incompletas o duplicadas.')
    if not d.estado.isin(STATES).all(): raise ValueError('Estado desconocido en el informe.')
    expected={(k,t) for k,ts in EXPECTED.items() for t in ts}
    observed=set(zip(d.etapa,d.tabla))
    if not observed.issubset(expected): raise ValueError('El informe incluye comprobaciones no reconocidas por este protocolo.')
    # El reporte es evidencia de una comparación realizada, no una prueba nueva.
    if 'max_diferencia_numerica' not in d: d['max_diferencia_numerica']=float('nan')
    numeric=pd.to_numeric(d.max_diferencia_numerica,errors='raise')
    if any(not math.isfinite(float(x)) or x<0 for x in numeric.dropna()): raise ValueError('Diferencia numérica inválida.')
    if (numeric[d.estado.eq('TOLERANCIA')].isna().any() or (numeric[d.estado.eq('TOLERANCIA')]>ATOL).any() or (numeric[d.estado.eq('EXACTO')].dropna()!=0).any()): raise ValueError('El estado declarado no coincide con la tolerancia del informe.')
    d['max_diferencia_numerica']=numeric
    if 'detalle' not in d: d['detalle']=''
    if 'filas' not in d: d['filas']=float('nan')
    missing=sorted(expected-observed)
    counts={s:int(d.estado.eq(s).sum()) for s in STATES}
    passed=counts['EXACTO']+counts['TOLERANCIA']
    completed=not missing and set(EXPECTED).issubset(meta.get('etapas',{}))
    overall='SATISFACTORIO' if completed and passed==len(expected) else 'INCOMPLETO' if not completed else 'CON_DIFERENCIAS'
    # Verificar el cierre nuevo y el original sin resolver rutas arbitrarias provenientes del JSON.
    closure=None
    def safe_id(s): return isinstance(s,str) and s not in ('.','..') and Path(s).name==s and '/' not in s and '\\' not in s
    orig=str(meta.get('expediente','')).replace('\\','/').rsplit('/',1)[-1]
    new=meta.get('etapas',{}).get('7')
    if safe_id(orig) and safe_id(new):
        a=w.parent/'benchmark_v32_paso7_resultados'/orig/'manifiesto.json'
        b=w/'benchmark_v32_paso7_resultados'/new/'manifiesto.json'
        if a.is_file() and b.is_file():
            ar=a.read_bytes(); br=b.read_bytes(); keys=['elegibles','bloqueados','referencia','promocion_autorizada']; aa=json.loads(ar); bb=json.loads(br)
            closure={'hash_original_coincide':sha(ar)==meta.get('hash_expediente'),'original':{k:aa[k] for k in keys},'reproduccion':{k:bb[k] for k in keys}}
            closure['coincide']=closure['hash_original_coincide'] and closure['original']==closure['reproduccion']
    if closure is not None and not closure['coincide']: overall='INCONSISTENTE'
    summary=dict(estado=overall,total=int(len(d)),esperadas=len(expected),satisfactorias=passed,porcentaje=100*passed/len(expected),conteos=counts,max_diferencia=None if numeric.dropna().empty else float(numeric.max()),faltantes=[list(x) for x in missing],sha256_csv=sha(raw),sha256_config=sha(meta_raw),tolerancia_absoluta=ATOL,origen=orig,etapas=meta.get('etapas',{}),versiones=meta.get('versiones_actuales',{}),diferencias_versiones=meta.get('diferencias_versiones',{}),cierre=closure)
    return d,summary,raw,meta_raw

def connect():
    with socket.create_connection(('127.0.0.1',5000),timeout=2): pass
    os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT','8'); os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES','0')
    from mlflow.tracking import MlflowClient
    return MlflowClient(tracking_uri=URI)

def find_runs(client,summary):
    exp=client.get_experiment_by_name(EXPERIMENT)
    if exp is None: return []
    filt=f"tags.sha256_csv = '{summary['sha256_csv']}' and tags.sha256_config = '{summary['sha256_config']}'"
    return list(client.search_runs([exp.experiment_id],filter_string=filt,max_results=100))

def register(workspace):
    d,s,raw,meta_raw=load(workspace)
    if s['estado'] in ('INCOMPLETO','INCONSISTENTE'): raise ValueError('Informe incompleto o inconsistente: no registrar como expediente final.')
    client=connect()
    for r in find_runs(client,s):
        if r.info.status=='FINISHED': print('Ya registrado:',r.info.run_id); return r.info.run_id
    exp=client.get_experiment_by_name(EXPERIMENT)
    eid=exp.experiment_id if exp else client.create_experiment(EXPERIMENT)
    r=client.create_run(eid,tags={'mlflow.runName':'Reproduccion_desde_cero_V33','sha256_csv':s['sha256_csv'],'sha256_config':s['sha256_config'],'estado_reproduccion':s['estado'],'promocion_autorizada':'false','alcance':'mismo_entorno_variables_preseleccionadas'})
    rid=r.info.run_id
    try:
        for k,v in {'total':s['total'],'esperadas':s['esperadas'],'satisfactorias':s['satisfactorias'],'porcentaje_satisfactorio':s['porcentaje'],**{k.lower():v for k,v in s['conteos'].items()}}.items(): client.log_metric(rid,k,v)
        if s['max_diferencia'] is not None: client.log_metric(rid,'max_diferencia_numerica',s['max_diferencia'])
        client.log_param(rid,'tolerancia_absoluta',ATOL); client.log_param(rid,'expediente_original',s['origen'])
        # Usar los bytes ya leídos para que el hash registrado corresponda al artefacto.
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); (p/'comparacion_reproducibilidad.csv').write_bytes(raw)
            # La configuración original contiene rutas locales: no se sube; solo su hash y resumen.
            (p/'resumen_reproducibilidad.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
            client.log_artifacts(rid,str(p))
        client.set_terminated(rid,status='FINISHED')
    except Exception:
        try: client.set_terminated(rid,status='FAILED')
        except Exception: pass
        raise
    print('Registro MLflow finalizado:',rid); print(f'{URI}/#/experiments/{eid}/runs/{rid}'); return rid

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=BASE/'reproduccion_desde_cero');p.add_argument('--mlflow',action='store_true');a=p.parse_args()
    if a.mlflow: register(a.workspace)
    else:
        _,s,_,_=load(a.workspace);print(json.dumps(s,indent=2,ensure_ascii=False))
