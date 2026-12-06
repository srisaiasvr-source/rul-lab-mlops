"""Cierre documental V3.2. No entrena, no evalúa test ni cambia modelos."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, shutil, uuid, zipfile
import pandas as pd
from gobernanza_v32 import evaluate, DEFAULT
from pareto_v32 import front, OBJECTIVES
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT='benchmark_v32_paso7_resultados'
SCRIPTS=['benchmark_fd001.py','benchmark_v31.py','comparacion_pareada_v32.py','sensibilidad_multicriterio_v32.py','optimizacion_v32.py','multisensor_v32.py','pareto_v32.py','gobernanza_v32.py','consolidar_v32.py']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p): return pd.read_csv(p,encoding='utf-8-sig')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def manifest(p):
    m=readj(p/'manifiesto.json'); require(m.get('test_oficial_utilizado') is False,f'{p.name}: protocolo no acreditado'); return m
def stage(root,i,name):
    require(Path(name).name==name and name not in ('.','..'),'ID inválido'); return root/f'benchmark_v32_paso{i}_resultados'/name
def latest(root,i,predicate):
    for p in sorted((root/f'benchmark_v32_paso{i}_resultados').glob('*'),reverse=True):
        if (p/'manifiesto.json').is_file():
            m=manifest(p)
            if predicate(m): return p
    raise ValueError(f'No se encuentra una ejecución compatible del paso {i}.')
def check_hashes(paths,meta):
    require([sha(p) for p in paths]==[v['sha256'] for v in meta['fuentes']], 'Hashes de fuentes no coinciden; no se consolida una cadena inconsistente.')
def chain(root,src,gov=None):
    a=manifest(src); h=sha(src/'manifiesto.json'); require(a['id']==src.name,'ID V3.1 inconsistente')
    p1=latest(root,1,lambda m:m['fuente_id']==src.name and m['sha256_manifiesto']==h and m['sha256_oof']==sha(src/'predicciones_oof.csv'))
    p2=latest(root,2,lambda m:m['fuente_id']==src.name and m['sha256_manifiesto']==h and m['sha256_ranking']==sha(src/'ranking.csv'))
    p6=Path(gov).resolve() if gov else latest(root,6,lambda m:m['origen_v31']==src.name)
    g=manifest(p6); require(g['origen_v31']==src.name and g['promocion_autorizada'] is False,'Gobernanza incompatible')
    p4=stage(root,4,g['origen_paso4']); p5=stage(root,5,g['origen_paso5']); b=manifest(p4); c=manifest(p5)
    p3=stage(root,3,b['origen_paso3']); o=manifest(p3)
    require(o['origen_v31']==src.name and o['sha256_origen']==h and b['origen_v31']==src.name and b['sha256_v31']==h and b['sha256_paso3']==sha(p3/'manifiesto.json') and b['sha256_selecciones']==sha(p3/'selecciones.csv'),'Linaje de optimización incompatible')
    require(c['origen_v31']==src.name and c['origen_paso4']==p4.name,'Pareto incompatible')
    require(all(a[k]==o[k]==b[k] for k in ['sha256_train','sha256_motor','features','seed']), 'Protocolo o particiones no coinciden')
    require(a['particiones']==b['particiones'] and [{k:v for k,v in x.items() if k!='internas'} for x in o['particiones']]==a['particiones'],'Particiones externas no coinciden')
    check_hashes([src/'manifiesto.json',src/'ranking.csv',src/'drift_agrupado.csv',p4/'manifiesto.json',p4/'ranking.csv',p4/'drift_agrupado.csv'],c)
    check_hashes([src/'manifiesto.json',p4/'manifiesto.json',p4/'ranking.csv',p4/'drift_agrupado.csv',p5/'manifiesto.json'],g)
    require(g['politica']==DEFAULT,'Política oficial distinta de la propuesta original; revisar antes de consolidar')
    cand=csv(p6/'candidatos.csv'); orig=csv(p5/'candidatos_rf.csv'); keys=['rmse','nasa_score_por_fila','sobreestimacion_pct','rmse_perturbado_max','simultaneo_rmse_max']
    require(set(cand.modelo)==set(orig.modelo) and np.allclose(cand.set_index('modelo').sort_index()[keys],orig.set_index('modelo').sort_index()[keys]),'Candidatos de gobernanza no coinciden con Pareto')
    actual=csv(p6/'decisiones.csv').set_index('modelo').sort_index(); expected,_=evaluate(cand,g['politica']); expected=expected.set_index('modelo').sort_index()
    require(actual.index.equals(expected.index) and actual.decision.equals(expected.decision) and np.allclose(actual[keys],expected[keys]) and actual.promocion_autorizada.astype(str).str.lower().eq('false').all(),'Decisión inconsistente o promoción autorizada')
    f,_=front(orig,OBJECTIVES['precision_robustez']); fset=set(f[f.no_dominado].modelo); recorded=next(x['frontera'] for x in c['resumen'] if x['alcance']=='rf' and x['analisis']=='precision_robustez'); require(fset==set(recorded),'Frontera inconsistente')
    return [src,p1,p2,p3,p4,p5,p6]

def table(df):
    def val(x):
        if pd.isna(x): return '—'
        return f'{x:.4f}' if isinstance(x,float) else str(x).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])
def run(root,src,gov=None):
    root=Path(root).resolve(); src=Path(src).resolve(); paths=chain(root,src,gov); a,p1,p2,p3,p4,p5,p6=paths
    dec=csv(p6/'decisiones.csv'); g=manifest(p6); eligible=int(dec.decision.eq('ELEGIBLE_PARA_REVISION').sum()); blocked=int(dec.decision.eq('BLOQUEADO_POR_REGLAS').sum()); base=csv(a/'ranking.csv'); freq=csv(p2/'frecuencias.csv'); opt=csv(p3/'comparacion_base_optimizado.csv'); multi=csv(p4/'ranking.csv'); pairs=csv(p1/'comparaciones.csv'); pareto=manifest(p5); rf_pair=pairs[((pairs.modelo_A=='Random Forest')&(pairs.modelo_B=='XGBoost'))|((pairs.modelo_B=='Random Forest')&(pairs.modelo_A=='XGBoost'))]; require(len(rf_pair)==1,'Falta comparación RF/XGBoost')
    out=root/ROOT/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),origen_v31=a.name,origenes=[{'etapa':i,'id':p.name,'sha256_manifiesto':sha(p/'manifiesto.json')} for i,p in enumerate(paths)],elegibles=eligible,bloqueados=blocked,referencia=g['referencia'],promocion_autorizada=False,test_oficial_utilizado=False,alcance='OOF retrospectivo FD001; expediente documental, no validación independiente',codigo_sha256=sha(Path(__file__)))
    lines=['# RUL Lab V3.2 — Expediente científico consolidado','',f"Ejecución: {out.name} · Origen V3.1: {a.name}",'','## Decisión de cierre',f'**{eligible} elegibles para revisión; {blocked} bloqueados; referencia {g["referencia"]}.** Ninguna promoción autorizada. No se modifica el modelo publicado.','',table(dec[['modelo','decision','criterios_cumplidos','motivos']]),'','## 1. Validación cruzada y selección','',table(base[['modelo','rmse','mae','r2','costo_multicriterio']]),'','## 2. Comparación pareada RF / XGBoost','',table(rf_pair[['modelo_A','modelo_B','diferencia_A_menos_B','ic95_inf','ic95_sup','ic_bonf_inf','ic_bonf_sup','resultado_ajustado']]),'','## 3. Sensibilidad de pesos','',table(freq[['modelo','victorias_unicas','cuota_fraccionaria_pct']]),'','Las cuotas describen combinaciones de pesos; no son probabilidades de superioridad.','','## 4. Optimización anidada','',table(opt[['modelo','rmse_base','rmse_optimizado','ic_bonf_inf','ic_bonf_sup','resultado_ajustado']]),'','## 5. Aumento multisensor','',table(multi[['modelo','rmse','sobreestimacion_pct','rmse_perturbado_max','simultaneo_rmse_max','costo_multicriterio']]),'','## 6. Pareto','',table(pd.DataFrame(pareto['resumen'])[['alcance','analisis','frontera']].assign(frontera=lambda x:x.frontera.map(lambda v:', '.join(v)))),'','## 7. Gobernanza y próximos requisitos','',*['- '+x for x in g['requisitos_pendientes']],'','## Limitaciones metodológicas','Los análisis son complementarios y retrospectivos sobre FD001. Los intervalos bootstrap sobre predicciones OOF fijas no capturan toda la incertidumbre del reentrenamiento. La búsqueda de hiperparámetros es limitada. Los pesos y reglas son exploratorios, no estándares aeronáuticos. Las perturbaciones son artificiales; no demuestran seguridad operacional. No se consultó el test oficial en estas etapas, pero el proyecto ya conoce sus resultados. Se requiere evaluación independiente con criterios fijados previamente. Los modelos V1/V2 publicados se mantienen intactos.','', '## Procedencia','',table(pd.DataFrame(meta['origenes']))]
    (out/'informe_consolidado.md').write_text('\n'.join(lines),encoding='utf-8'); (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8'); dec.to_csv(out/'decisiones.csv',index=False,encoding='utf-8-sig')
    # Copiar evidencias y código sin modelos ni datos fuente. Los CSV OOF son resultados, no datos fuente completos.
    evidence=out/'evidencias'; evidence.mkdir(); index=[]
    for i,p in enumerate(paths):
        dest=evidence/f'{i:02d}_{p.name}'; dest.mkdir()
        for f in sorted(p.iterdir()):
            if f.is_file() and f.suffix.lower() in {'.csv','.json','.png','.md'}:
                shutil.copy2(f,dest/f.name)
    code=out/'codigo'; code.mkdir()
    for n in SCRIPTS:
        if (root/n).is_file(): shutil.copy2(root/n,code/n)
    for f in sorted(out.rglob('*')):
        if f.is_file(): index.append({'archivo':f.relative_to(out).as_posix(),'sha256':sha(f),'bytes':f.stat().st_size})
    pd.DataFrame(index).to_csv(out/'inventario_sha256.csv',index=False,encoding='utf-8-sig')
    with zipfile.ZipFile(out/'expediente_v32.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.name!='expediente_v32.zip': z.write(f,f.relative_to(out).as_posix())
    print(f'Consolidado: {eligible} elegibles, {blocked} bloqueados. Promoción: NO.'); print('Resultados:',out); return out

def verify(out):
    out=Path(out); inv=csv(out/'inventario_sha256.csv'); require(inv.archivo.is_unique,'Inventario duplicado')
    for r in inv.itertuples():
        p=(out/r.archivo).resolve(); require(p.is_relative_to(out.resolve()) and p.is_file() and sha(p)==r.sha256 and p.stat().st_size==r.bytes,'Archivo alterado o ausente: '+r.archivo)
    with zipfile.ZipFile(out/'expediente_v32.zip') as z:
        names=z.namelist(); expected=set(inv.archivo)|{'inventario_sha256.csv'}
        require(len(names)==len(expected) and set(names)==expected,'Contenido ZIP inconsistente')
        for name in names:
            require(hashlib.sha256(z.read(name)).hexdigest()==sha(out/name),'ZIP alterado: '+name)
    return len(inv)
def register(out,uri):
    import mlflow
    out=Path(out); n=verify(out); m=readj(out/'manifiesto.json'); mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_V32_Consolidacion')
    existing=mlflow.search_runs(filter_string=f"tags.expediente_id = '{m['id']}' AND attributes.status = 'FINISHED'")
    if not existing.empty: print('Ya registrado:',existing.iloc[0].run_id); return
    with mlflow.start_run(run_name=m['id']) as rr:
        mlflow.set_tags({'expediente_id':m['id'],'promocion_autorizada':'false','alcance':'OOF retrospectivo; consolidacion documental'})
        mlflow.log_params({'origen_v31':m['origen_v31'],'referencia':m['referencia']}); mlflow.log_metrics({'elegibles':m['elegibles'],'bloqueados':m['bloqueados'],'archivos_verificados':n}); mlflow.log_artifact(str(out/'expediente_v32.zip')); mlflow.log_artifact(str(out/'informe_consolidado.md')); mlflow.log_artifact(str(out/'manifiesto.json')); print('MLflow run:',rr.info.run_id)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--run',type=Path); p.add_argument('--governance-run',type=Path); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); args=p.parse_args()
    if args.register_only: register(args.register_only,args.uri)
    else:
        if not args.run: p.error('--run obligatorio')
        out=run(args.root,args.run,args.governance_run); print('Archivos verificados:',verify(out))
        if args.mlflow: register(out,args.uri)
