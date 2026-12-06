"""Paso 6: revisión experimental de candidatos. Nunca promueve ni entrena."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, uuid
import pandas as pd
import numpy as np
from pareto_v32 import sha, readj, readcsv, load, front, OBJECTIVES, RF_NAMES
BASE=Path(__file__).resolve().parent
ROOT='benchmark_v32_paso6_resultados'
REF='RF base'
DEFAULT={'rmse_tolerancia_ciclos':0.,'nasa_tolerancia_por_fila':0.,'sobreestimacion_tolerancia_pp':0.,'mejora_drift_individual_pct':10.,'drift_simultaneo_tolerancia_ciclos':0.}
METRICS=['rmse','nasa_score_por_fila','sobreestimacion_pct','rmse_perturbado_max','simultaneo_rmse_max']
LABELS={'rmse':'RMSE limpio','nasa_score_por_fila':'NASA Score por fila','sobreestimacion_pct':'Sobreestimaciones >30 ciclos (%)','rmse_perturbado_max':'Peor RMSE individual','simultaneo_rmse_max':'Peor RMSE simultáneo'}

def evaluate(frame,policy):
    if set(policy)!=set(DEFAULT) or any(not np.isfinite(x) or x<0 for x in policy.values()) or policy['mejora_drift_individual_pct']>100: raise ValueError('Política inválida')
    if set(frame.modelo)!=RF_NAMES or frame.modelo.duplicated().any(): raise ValueError('Se requieren las seis variantes RF.')
    frame=frame.copy(); frame[METRICS]=frame[METRICS].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(frame[METRICS]).all().all() or (frame[METRICS]<0).any().any(): raise ValueError('Métricas inválidas')
    ref=frame.set_index('modelo').loc[REF]; limits=[ref.rmse+policy['rmse_tolerancia_ciclos'],ref.nasa_score_por_fila+policy['nasa_tolerancia_por_fila'],ref.sobreestimacion_pct+policy['sobreestimacion_tolerancia_pp'],ref.rmse_perturbado_max*(1-policy['mejora_drift_individual_pct']/100),ref.simultaneo_rmse_max+policy['drift_simultaneo_tolerancia_ciclos']]
    rows=[]; checks=[]
    for _,r in frame.iterrows():
        name=r.modelo; failed=[]
        for key,lim in zip(METRICS,limits):
            ok=bool(r[key]<=lim+1e-10); failed += [] if ok else [LABELS[key]]
            checks.append(dict(modelo=name,criterio=key,valor=float(r[key]),limite=float(lim),delta=float(r[key]-ref[key]),cumple=ok if name!=REF else None))
        status='REFERENCIA' if name==REF else 'ELEGIBLE_PARA_REVISION' if not failed else 'BLOQUEADO_POR_REGLAS'
        rows.append(dict(modelo=name,decision=status,criterios_cumplidos=None if name==REF else len(METRICS)-len(failed),motivos='Referencia, no se evalúa para promoción' if name==REF else '; '.join(failed) or 'Cumple filtros puntuales; requiere revisión',promocion_autorizada=False,**{k:float(r[k]) for k in METRICS}))
    return pd.DataFrame(rows),pd.DataFrame(checks)

def locate(root,source,p5):
    paths=[Path(p5).resolve()] if p5 else sorted((root/'benchmark_v32_paso5_resultados').glob('*'),reverse=True)
    for p in paths:
        if not (p/'manifiesto.json').is_file(): continue
        m=readj(p/'manifiesto.json')
        if m.get('origen_v31')!=source.name: continue
        multi=root/'benchmark_v32_paso4_resultados'/m['origen_paso4']
        sources=[source/'manifiesto.json',source/'ranking.csv',source/'drift_agrupado.csv',multi/'manifiesto.json',multi/'ranking.csv',multi/'drift_agrupado.csv']
        if not all(x.is_file() for x in sources): continue
        if [sha(x) for x in sources]!=[x['sha256'] for x in m.get('fuentes',[])]: continue
        if m.get('test_oficial_utilizado') is not False: continue
        return p,multi
    raise ValueError('No se encontró Paso 5 compatible con hashes de V3.1/Paso 4. Ejecuta Pareto nuevamente o indica --pareto-run.')

def run(root,source,p5=None):
    root=Path(root).resolve(); source=Path(source).resolve(); p5,multi=locate(root,source,p5)
    rf,_,a,b=load(root,source,multi)
    # Verifica simultáneos con la misma cobertura y escenarios de Paso 4.
    d=readcsv(multi/'drift_agrupado.csv'); sim=d[d.tipo=='simultaneo']
    for _,r in rf.iterrows():
        q=sim[sim.modelo==r.modelo]
        if len(q)!=4 or set(q.desviaciones.astype(float))!={-1.,-.5,.5,1.} or not (q.n==a['filas']).all() or not np.isfinite(q.rmse).all() or not np.isclose(q.rmse.max(),r.simultaneo_rmse_max,rtol=1e-8): raise ValueError('Estrés simultáneo no verificable: '+r.modelo)
    # Recalcula Pareto, coteja con resumen publicado de Paso 5.
    t,_=front(rf,OBJECTIVES['precision_robustez']); pm=readj(p5/'manifiesto.json'); item=next(x for x in pm['resumen'] if x['alcance']=='rf' and x['analisis']=='precision_robustez')
    if set(t[t.no_dominado].modelo)!=set(item['frontera']): raise ValueError('Frontera inconsistente')
    decisions,checks=evaluate(rf,DEFAULT); decisions=decisions.merge(t[['modelo','no_dominado']],on='modelo',validate='one_to_one')
    out=root/ROOT/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    paths=[source/'manifiesto.json',multi/'manifiesto.json',multi/'ranking.csv',multi/'drift_agrupado.csv',p5/'manifiesto.json']
    # Comparaciones ajustadas ya calculadas contra RF optimizado (no RF base).
    ci=readcsv(multi/'comparacion_pareada.csv'); ci.to_csv(out/'intervalos_vs_rf_optimizado.csv',index=False,encoding='utf-8-sig')
    rf.to_csv(out/'candidatos.csv',index=False,encoding='utf-8-sig'); decisions.to_csv(out/'decisiones.csv',index=False,encoding='utf-8-sig'); checks.to_csv(out/'controles.csv',index=False,encoding='utf-8-sig')
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),origen_v31=source.name,origen_paso4=multi.name,origen_paso5=p5.name,referencia=REF,politica=DEFAULT,politica_exploratoria=True,fuentes=[{'ruta':str(x),'sha256':sha(x)} for x in paths],sha256_codigo=sha(Path(__file__)),test_oficial_utilizado=False,promocion_autorizada=False,requisitos_pendientes=['Validación independiente con criterios fijados antes de evaluarla','Revisión humana de riesgo y umbrales','Entrenamiento final y versionado del modelo candidato','Verificación de reproducibilidad, SHAP y monitoreo del modelo final'])
    (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# Paso 6 — Gobernanza experimental','',f'Ejecución: {out.name}. Referencia: RF base.','Política exploratoria propuesta después de observar FD001; no es certificación ni criterio confirmatorio.','', '| Modelo | Decisión | Motivos |','|---|---|---|']
    for _,r in decisions.iterrows(): lines.append(f'| {r.modelo} | {r.decision} | {r.motivos} |')
    lines+=['','## Alcance','Las reglas comparan estimaciones puntuales OOF bajo el mismo protocolo; no constituyen prueba de no inferioridad. Los intervalos adjuntos son frente a RF optimizado, no frente a RF base. No se modifica ningún modelo, alias ni registro de producción. Una decisión elegible solo permite revisión.','', '## Pendientes de promoción']+['- '+x for x in meta['requisitos_pendientes']]
    (out/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    print(decisions[['modelo','decision','motivos']].to_string(index=False)); print('Resultados:',out); return out

def register(out,uri):
    import mlflow
    out=Path(out); m=readj(out/'manifiesto.json'); d=readcsv(out/'decisiones.csv'); mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_V32_Gobernanza')
    if not mlflow.search_runs(filter_string=f"tags.gobernanza_id = '{m['id']}' AND attributes.status = 'FINISHED'").empty: print('Ya registrado.'); return
    with mlflow.start_run(run_name=m['id']):
        mlflow.set_tags({'gobernanza_id':m['id'],'promocion_autorizada':'false','protocolo':'OOF exploratorio'}); mlflow.log_params(m['politica']); mlflow.log_metrics({'elegibles':int((d.decision=='ELEGIBLE_PARA_REVISION').sum()),'bloqueados':int((d.decision=='BLOQUEADO_POR_REGLAS').sum())}); mlflow.log_artifacts(str(out))
    print('MLflow: evidencia registrada, sin Model Registry ni cambios de alias.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--run',type=Path); p.add_argument('--pareto-run',type=Path); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); args=p.parse_args()
    if args.register_only: register(args.register_only,args.uri)
    else:
        if args.run is None: p.error('--run es obligatorio')
        out=run(args.root,args.run,args.pareto_run)
        if args.mlflow: register(out,args.uri)
