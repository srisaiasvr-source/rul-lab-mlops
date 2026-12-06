"""Reejecución aislada V3.1–V3.2 y, opcionalmente, benchmark histórico V3.0."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, shutil, subprocess, sys, csv, platform, uuid

ROOT = Path(__file__).resolve().parent
EXP = 'benchmark_v32_paso7_resultados/20261205_003137_48b381'
HIST = 'benchmark_resultados/20261204_225736_9e9aee'
SCRIPTS = ['benchmark_v31.py','comparacion_pareada_v32.py','sensibilidad_multicriterio_v32.py','optimizacion_v32.py','multisensor_v32.py','pareto_v32.py','gobernanza_v32.py','consolidar_v32.py']
FOLDERS = ['benchmark_v31_resultados'] + [f'benchmark_v32_paso{i}_resultados' for i in range(1,8)]
ATOL = 1e-6

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def req(ok,msg):
    if not ok: raise ValueError(msg)
def env():
    import numpy,pandas,sklearn,xgboost
    return dict(python=platform.python_version(),numpy=numpy.__version__,pandas=pandas.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
def inventory(exp):
    with (exp/'inventario_sha256.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    req(bool(rows) and len({r['archivo'] for r in rows})==len(rows),'Inventario vacío o duplicado')
    for r in rows:
        p=(exp/r['archivo']).resolve(); req(p.is_relative_to(exp) and p.is_file() and sha(p)==r['sha256'] and p.stat().st_size==int(r['bytes']),'Evidencia original alterada/ausente: '+r['archivo'])
    return len(rows)
def sources(exp):
    m=read(exp/'manifiesto.json'); ret=[]
    for i,x in enumerate(m['origenes']):
        req(x['etapa']==i,'Orden de etapas inesperado'); p=exp/'evidencias'/f'{i:02d}_{x["id"]}'
        req(p.is_dir() and sha(p/'manifiesto.json')==x['sha256_manifiesto'],'Manifiesto de origen inválido')
        ret.append(p)
    req(len(ret)==7,'Se requieren siete etapas de origen'); return ret

def prepare(w,exp,hist):
    req(not w.exists(),'La carpeta ya existe. Utiliza otra ruta o reanuda la ejecución.')
    n=inventory(exp); refs=sources(exp); meta=[read(p/'manifiesto.json') for p in refs]
    code=exp/'codigo'; expected={'benchmark_fd001.py':meta[0]['sha256_motor'], **{SCRIPTS[i]:meta[i]['sha256_codigo'] for i in range(7)}, 'consolidar_v32.py':read(exp/'manifiesto.json')['codigo_sha256']}
    for name,digest in expected.items(): req(sha(code/name)==digest,'Código original no coincide: '+name)
    req(sha(ROOT/'train_FD001.txt')==meta[0]['sha256_train'],'train_FD001.txt no coincide con el original')
    features=meta[0]['features']; req(len(features)==17 and len(set(features))==17,'Variables originales inválidas')
    w.mkdir(parents=True); shutil.copy2(ROOT/'train_FD001.txt',w/'train_FD001.txt')
    for name in expected: shutil.copy2(code/name,w/name)
    # Solo nombres de variables; no se copia ningún registro de referencia ni modelo entrenado.
    with (w/'X_train_reference.csv').open('w',encoding='utf-8',newline='') as f: csv.writer(f).writerow(features)
    versions=env(); differences={str(i):{k:{'original':v,'actual':versions.get(k)} for k,v in m.get('versiones',{}).items() if k in versions and versions[k]!=v} for i,m in enumerate(meta)}
    config=dict(expediente=str(exp),historico=str(hist),hash_expediente=sha(exp/'manifiesto.json'),codigo=expected,train_sha=meta[0]['sha256_train'],features=features,versiones_actuales=versions,diferencias_versiones=differences,archivos_originales_verificados=n,etapas={},fecha_utc=datetime.now(timezone.utc).isoformat())
    write(w/'reproduccion.json',config)
    (w/'requirements_entorno_actual.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    print('PREPARACION COMPLETA:',w); print('Archivos originales verificados:',n); print('Versiones:',versions); print('Diferencias de versiones:',{k:v for k,v in differences.items() if v} or 'Ninguna en las versiones documentadas'); print('Sin modelos ni predicciones originales copiados.')

# Las claves alinean observaciones sin depender del orden de rankings.
TABLES = {
0:[('ranking.csv',['modelo']),('metricas_folds.csv',['fold','modelo']),('predicciones_oof.csv',['modelo','unit','cycle']),('drift_agrupado.csv',['modelo','sensor','desviaciones']),('intervalos.csv',['modelo','metrica']),('diferencias_pareadas.csv',['referencia','comparador','metrica'])],
1:[('comparaciones.csv',['modelo_A','modelo_B'])],
2:[('frecuencias.csv',['modelo']),('escenarios.csv',['peso_rmse','peso_nasa_score_por_fila','peso_sobreestimacion_pct','peso_drift_medio_positivo_pct'])],
3:[('resumen.csv',['modelo','variante']),('comparacion_base_optimizado.csv',['modelo']),('selecciones.csv',['fold_externo','modelo']),('metricas_folds.csv',['fold','modelo','variante']),('busqueda_interna.csv',['fold_externo','modelo','config_id']),('predicciones_oof.csv',['modelo','variante','unit','cycle'])],
4:[('ranking.csv',['modelo']),('metricas_folds.csv',['fold','modelo']),('predicciones_oof.csv',['modelo','unit','cycle']),('drift_agrupado.csv',['modelo','tipo','sensor','desviaciones']),('comparacion_pareada.csv',['modelo','referencia'])],
5:[('fronteras.csv',['alcance','analisis','modelo']),('dominancias.csv',['alcance','analisis','dominador','dominado'])],
6:[('decisiones.csv',['modelo']),('controles.csv',['modelo','criterio'])],
7:[('decisiones.csv',['modelo'])],
'historico':[('metricas.csv',['modelo','conjunto']),('predicciones.csv',['modelo','conjunto','unit','cycle']),('curvas_aprendizaje.csv',['modelo','motores','repeticion']),('drift.csv',['modelo','sensor','desviaciones'])]
}
def compare_table(old,new,keys):
    import numpy as np, pandas as pd
    a=pd.read_csv(old); b=pd.read_csv(new)
    # Los tiempos son dependientes del hardware y no son resultados reproducibles.
    cols=[c for c in a if not ('segundos' in c or 'tiempo' in c)]
    bcols=[c for c in b if not ('segundos' in c or 'tiempo' in c)]
    if set(cols)!=set(bcols) or len(a)!=len(b): return dict(tabla=old.name,estado='DIFERENTE',detalle='Columnas o número de filas distintos')
    a=a[cols]; b=b[cols]
    if keys is None:
        # Para las tablas de Pareto y contrastes, las claves de texto identifican el escenario.
        keys=[c for c in cols if a[c].dtype.kind in 'OUS' and not b[c].dtype.kind in 'biufc']
    if keys:
        if not set(keys).issubset(cols): return dict(tabla=old.name,estado='NO_VERIFICADO',detalle='Claves no disponibles: '+str(keys))
        # Convertir claves con NA a texto para mantener la alineación.
        a=a.sort_values(keys,kind='stable').reset_index(drop=True); b=b.sort_values(keys,kind='stable').reset_index(drop=True)
    else: a=a.reset_index(drop=True); b=b.reset_index(drop=True)
    errors=[]; mx=0.; exact=True
    for c in cols:
        x,y=a[c],b[c]
        if x.dtype.kind in 'iuf' and y.dtype.kind in 'iuf' and c not in (keys or []):
            xx=x.to_numpy(float); yy=y.to_numpy(float); valid=np.isfinite(xx)&np.isfinite(yy)
            if valid.any(): mx=max(mx,float(np.max(abs(xx[valid]-yy[valid]))))
            exact=exact and bool(np.array_equal(xx,yy,equal_nan=True))
            # Enteros y contadores exactos; restantes tolerancia absoluta explícita.
            atol=0. if x.dtype.kind in 'iu' and y.dtype.kind in 'iu' else ATOL
            ok=np.isclose(xx,yy,rtol=0,atol=atol,equal_nan=True)
        else:
            ok=(x.fillna('<NA>').astype(str)==y.fillna('<NA>').astype(str)).to_numpy(); exact=exact and bool(ok.all())
        if not ok.all(): errors.append(f'{c}: {int((~ok).sum())} diferencias')
    return dict(tabla=old.name,filas=len(a),estado='DIFERENTE' if errors else 'EXACTO' if exact else 'TOLERANCIA',max_diferencia_numerica=mx,detalle='; '.join(errors))

def stage(w,folder,script,args):
    parent=w/folder; before=set(parent.glob('*')); subprocess.run([sys.executable,str(w/script),*map(str,args)],cwd=w,check=True)
    new=[p for p in set(parent.glob('*'))-before if (p/'manifiesto.json').is_file()]; req(len(new)==1,'No se identificó una única ejecución nueva: '+folder); return new[0]

def check_workspace(w,c):
    req(sha(w/'train_FD001.txt')==c['train_sha'],'Dataset de réplica alterado')
    for name,digest in c['codigo'].items(): req(sha(w/name)==digest,'Código de réplica alterado: '+name)
    with (w/'X_train_reference.csv').open(encoding='utf-8',newline='') as f: req(list(csv.reader(f))==[c['features']],'Variables de réplica alteradas')

def execute(w,until,historical,jobs):
    c=read(w/'reproduccion.json'); exp=Path(c['expediente']); req(sha(exp/'manifiesto.json')==c['hash_expediente'],'Expediente original cambiado'); inventory(exp); check_workspace(w,c); refs=sources(exp); meta=[read(x/'manifiesto.json') for x in refs]
    req(env()==c['versiones_actuales'],'Cambió el entorno desde la preparación. Inicia una nueva réplica.')
    results=c['etapas']; reports=[]
    for i in range(until+1):
        key=str(i); print(f'\n=== ETAPA {i}: {SCRIPTS[i]} ===',flush=True)
        src=w/FOLDERS[0]/results['0'] if i else None
        if key not in results:
            args= ['--folds',meta[0]['folds'],'--bootstrap',meta[0]['bootstrap'],'--jobs',jobs] if i==0 else ['--run',src]
            if i==1: args+=['--bootstrap',meta[1]['bootstrap']]
            if i==2: args+=['--step',meta[2]['paso_pp']]
            if i==3: args+=['--inner',meta[3]['folds_internos'],'--bootstrap',meta[3]['bootstrap'],'--jobs',jobs]
            if i==4: args+=['--opt-run',w/FOLDERS[3]/results['3'],'--bootstrap',meta[4]['bootstrap'],'--jobs',jobs]
            if i==5: args+=['--multi-run',w/FOLDERS[4]/results['4']]
            if i==6: args+=['--pareto-run',w/FOLDERS[5]/results['5']]
            if i==7: args+=['--governance-run',w/FOLDERS[6]/results['6']]
            out=stage(w,FOLDERS[i],SCRIPTS[i],args); results[key]=out.name; write(w/'reproduccion.json',c)
        else: out=w/FOLDERS[i]/results[key]
        ref=refs[i] if i<7 else exp
        for name,keys in TABLES[i]:
            if (ref/name).is_file() and (out/name).is_file(): r=compare_table(ref/name,out/name,keys)
            else: r=dict(tabla=name,estado='NO_VERIFICADO',detalle='Archivo ausente')
            reports.append(dict(etapa=i,**r))
        if i in (0,3,4):
            same=read(ref/'manifiesto.json')['particiones']==read(out/'manifiesto.json')['particiones']; reports.append(dict(etapa=i,tabla='Particiones por motor',estado='EXACTO' if same else 'DIFERENTE'))
        if i==7:
            n=inventory(out); a,b=read(exp/'manifiesto.json'),read(out/'manifiesto.json'); keys=['elegibles','bloqueados','referencia','promocion_autorizada']; reports.append(dict(etapa=i,tabla='Decision de cierre',estado='EXACTO' if all(a[k]==b[k] for k in keys) else 'DIFERENTE',detalle=f'{n} archivos nuevos verificados'))
        save_report(w,reports)
    if historical:
        ref=Path(c['historico']); m=read(ref/'manifiesto.json'); req(sha(w/'benchmark_fd001.py')==m['codigo_sha256'],'Código histórico distinto del snapshot; no se ejecuta')
        req(c['features']==m['features'],'Variables históricas distintas')
        for n,d in m['sha256'].items():
            req(sha(ROOT/n)==d,'Dataset histórico distinto: '+n)
            if not (w/n).exists(): shutil.copy2(ROOT/n,w/n)
            req(sha(w/n)==d,'Archivo histórico de réplica distinto: '+n)
        if 'historico' not in results:
            out=stage(w,'benchmark_resultados','benchmark_fd001.py',['--repeats',m['repeticiones_curva'],'--jobs',jobs]); results['historico']=out.name; write(w/'reproduccion.json',c)
        else: out=w/'benchmark_resultados'/results['historico']
        for name,keys in TABLES['historico']: reports.append(dict(etapa='historico',**compare_table(ref/name,out/name,keys)))
        same=all(m[k]==read(out/'manifiesto.json')[k] for k in ('motores_train','motores_val','features')); reports.append(dict(etapa='historico',tabla='Particion 80/20',estado='EXACTO' if same else 'DIFERENTE'))
        save_report(w,reports)

def save_report(w,reports):
    import pandas as pd
    d=pd.DataFrame(reports); d.to_csv(w/'comparacion_reproducibilidad.csv',index=False,encoding='utf-8-sig'); print(d[['etapa','tabla','estado']].to_string(index=False)); print('Resumen:',d.estado.value_counts().to_dict()); print('Informe:',w/'comparacion_reproducibilidad.csv',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument('--preparar',action='store_true'); mode.add_argument('--ejecutar',action='store_true'); p.add_argument('--workspace',type=Path,default=ROOT/'reproduccion_desde_cero'); p.add_argument('--expediente',type=Path,default=ROOT/EXP); p.add_argument('--benchmark-historico',type=Path,default=ROOT/HIST); p.add_argument('--hasta',type=int,choices=range(8),default=7); p.add_argument('--historico',action='store_true'); p.add_argument('--jobs',type=int,default=-1); a=p.parse_args()
    if a.preparar: prepare(a.workspace.resolve(),a.expediente.resolve(),a.benchmark_historico.resolve())
    else: execute(a.workspace.resolve(),a.hasta,a.historico,a.jobs)
