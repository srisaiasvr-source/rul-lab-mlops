"""Paso 5. Pareto retrospectivo de resultados OOF; no entrena ni lee test oficial."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, uuid
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
ROOT='benchmark_v32_paso5_resultados'
CORE=['rmse','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct','rmse_perturbado_max']
OBJECTIVES={
 'precision_robustez':['rmse','rmse_perturbado_max'],
 'precision_riesgo_robustez':['rmse','nasa_score_por_fila','sobreestimacion_pct','rmse_perturbado_max'],
 'criterios_v31':['rmse','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct'],
 'estres_simultaneo':['rmse','simultaneo_rmse_max'],
}
LABELS={'rmse':'RMSE limpio (ciclos)','nasa_score_por_fila':'NASA Score / fila','sobreestimacion_pct':'Sobreestimaciones >30 ciclos (%)','drift_medio_positivo_pct':'Degradación positiva media (%)','rmse_perturbado_max':'Peor RMSE individual (ciclos)','simultaneo_rmse_max':'Peor RMSE simultáneo (ciclos)'}
RF_NAMES={'RF base','RF aumento V2','RF optimizado','RF optimizado + V2','RF V3 multisensor 0.25','RF V3 multisensor 0.50'}
OTHER_NAMES={'Regresión lineal','Gradient Boosting','XGBoost'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readcsv(p): return pd.read_csv(p,encoding='utf-8-sig')
def locate(root,source):
    matches=[]
    for p in (root/'benchmark_v32_paso4_resultados').glob('*'):
        if not (p/'manifiesto.json').is_file(): continue
        m=readj(p/'manifiesto.json')
        if m.get('origen_v31')==source.name and m.get('sha256_v31')==sha(source/'manifiesto.json'): matches.append(p)
    if not matches: raise FileNotFoundError('No se encontró Paso 4 compatible. Usa --multi-run con la carpeta real.')
    return sorted(matches)[-1]

def validate_frame(df,keys):
    if df.empty or df.modelo.duplicated().any() or not df.modelo.notna().all(): raise ValueError('Candidatos vacíos o duplicados.')
    for k in keys:
        df[k]=pd.to_numeric(df[k],errors='raise')
        if not np.isfinite(df[k]).all() or (df[k]<0).any(): raise ValueError('Métrica inválida: '+k)
    return df

def front(df,keys):
    """Todos los objetivos minimizan. Empates exactos no dominan; valores completos sin redondear."""
    df=validate_frame(df.copy(),keys).reset_index(drop=True)
    x=df[keys].to_numpy(float); names=df.modelo.tolist(); edges=[]; dominated=[]
    for i in range(len(x)):
        dom=[j for j in range(len(x)) if j!=i and np.all(x[j]<=x[i]) and np.any(x[j]<x[i])]
        dominated.append(dom)
        edges.extend({'dominador':names[j],'dominado':names[i]} for j in dom)
    df['no_dominado']=[not z for z in dominated]; df['numero_dominadores']=[len(z) for z in dominated]
    df['dominado_por']=['; '.join(names[j] for j in z) for z in dominated]
    # capas sucesivas de Pareto, no un orden total entre modelos
    remaining=set(range(len(x))); layers={}; layer=1
    while remaining:
        take=[i for i in remaining if not any(j in remaining for j in dominated[i])]
        if not take: raise RuntimeError('Dominancia cíclica inesperada.')
        for i in take: layers[i]=layer
        remaining.difference_update(take); layer+=1
    df['capa_pareto']=[layers[i] for i in range(len(x))]
    return df.sort_values(['capa_pareto',keys[0],'modelo']).reset_index(drop=True),pd.DataFrame(edges,columns=['dominador','dominado'])

def load(root,source,multi):
    a=readj(source/'manifiesto.json'); b=readj(multi/'manifiesto.json')
    if b.get('origen_v31')!=source.name or b.get('sha256_v31')!=sha(source/'manifiesto.json'): raise ValueError('La procedencia V3.1 de Paso 4 no coincide.')
    for k in ['sha256_train','sha256_motor','features','particiones','folds','seed']:
        if k not in a or a[k]!=b.get(k): raise ValueError('Protocolo no coincide: '+k)
    if a.get('test_oficial_utilizado') is not False or b.get('test_oficial_utilizado') is not False: raise ValueError('El protocolo debe excluir test oficial.')
    old=readcsv(source/'ranking.csv'); rf=readcsv(multi/'ranking.csv')
    if set(rf.modelo)!=RF_NAMES or len(rf)!=6 or not OTHER_NAMES.issubset(set(old.modelo)): raise ValueError('Faltan candidatos esperados.')
    rf=validate_frame(rf,CORE+['simultaneo_rmse_max']); old=validate_frame(old,CORE[:-1]);
    if not (rf.n==a['filas']).all() or not (old.n==a['filas']).all(): raise ValueError('Cobertura OOF distinta.')
    # Comprueba mismos escenarios y número de filas para cada modelo, más coincidencia numérica de los controles duplicados.
    d0=readcsv(source/'drift_agrupado.csv'); d1=readcsv(multi/'drift_agrupado.csv'); d1=d1[d1.tipo=='individual'].copy()
    expected={(s,float(h)) for s in b['sensores'] for h in b['shifts_individuales']}
    if not expected: raise ValueError('Escenarios vacíos.')
    for frame,summary in [(d0,old),(d1,rf)]:
        for name in summary.modelo:
            q=frame[frame.modelo==name]; got=set(zip(q.sensor,q.desviaciones.astype(float)))
            if got!=expected or len(q)!=len(expected) or not (q.n==a['filas']).all() or not np.isfinite(q.rmse).all(): raise ValueError('Escenarios no comparables: '+name)
    for new,prev in [('RF base','Random Forest'),('RF aumento V2','Random Forest + aumento V2')]:
        q=rf.set_index('modelo').loc[new]; p=old.set_index('modelo').loc[prev]
        if not np.allclose(q[CORE[:-1]].astype(float),p[CORE[:-1]].astype(float),rtol=1e-6,atol=1e-7): raise ValueError('Control duplicado no coincide: '+new)
        x=d1[d1.modelo==new].sort_values(['sensor','desviaciones']).rmse.to_numpy(); y=d0[d0.modelo==prev].sort_values(['sensor','desviaciones']).rmse.to_numpy()
        if not np.allclose(x,y,rtol=1e-6,atol=1e-7): raise ValueError('Control de drift no coincide: '+new)
    for name in rf.modelo:
        q=d1[d1.modelo==name]; val=float(rf.loc[rf.modelo==name,'rmse_perturbado_max'].iloc[0]);
        if not np.isclose(q.rmse.max(),val,rtol=1e-8): raise ValueError('RMSE máximo inconsistente: '+name)
    rf=rf[['modelo']+CORE+['simultaneo_rmse_max']].copy(); rf['origen']='Paso 4'
    extra=old[old.modelo.isin(OTHER_NAMES)][['modelo']+CORE[:-1]].copy(); extra['rmse_perturbado_max']=extra.modelo.map(d0.groupby('modelo').rmse.max()); extra['origen']='V3.1 (base)'
    expanded=pd.concat([rf.drop(columns='simultaneo_rmse_max'),extra],ignore_index=True)
    return rf,validate_frame(expanded,CORE),a,b

def chart(out,df,keys,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,6)); x,y=keys
    for yes,color,label in [(False,'#94a3b8','Dominado'),(True,'#0d9488','No dominado')]:
        q=df[df.no_dominado==yes]; ax.scatter(q[x],q[y],c=color,label=label,s=70,zorder=3)
    q=df[df.no_dominado].sort_values(x); ax.plot(q[x],q[y],color='#0d9488',linestyle='--',alpha=.6)
    for i,(_,r) in enumerate(df.iterrows()):
        ax.annotate(str(i+1),(r[x],r[y]),xytext=(5,4 if i%2==0 else -12),textcoords='offset points',fontsize=9,fontweight='bold')
    ax.set(xlabel=LABELS[x],ylabel=LABELS[y],title=title); ax.legend(); ax.grid(alpha=.2); ax.margins(.1); fig.tight_layout(); fig.savefig(out,dpi=180); plt.close(fig)

def run(root,source,multi):
    source=Path(source).resolve(); multi=Path(multi).resolve() if multi else locate(root,source)
    rf,expanded,a,b=load(root,source,multi)
    out=root/ROOT/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    summary=[]; tables=[]; pairs=[]
    for scope,frame in [('rf',rf),('ampliado',expanded)]:
        for mode,keys in OBJECTIVES.items():
            if mode=='estres_simultaneo' and scope!='rf': continue
            t,e=front(frame,keys); t.insert(0,'analisis',mode); t.insert(0,'alcance',scope); t.insert(2,'numero_grafico',range(1,len(t)+1)); tables.append(t)
            e.insert(0,'analisis',mode); e.insert(0,'alcance',scope); pairs.append(e)
            summary.append(dict(alcance=scope,analisis=mode,objetivos=keys,candidatos=len(t),frontera=t[t.no_dominado].modelo.tolist()))
            if len(keys)==2: chart(out/f'{scope}_{mode}.png',t,keys,f'Pareto {scope} · {mode.replace("_"," ")}')
    pd.concat(tables,ignore_index=True).to_csv(out/'fronteras.csv',index=False,encoding='utf-8-sig'); pd.concat(pairs,ignore_index=True).to_csv(out/'dominancias.csv',index=False,encoding='utf-8-sig')
    rf.to_csv(out/'candidatos_rf.csv',index=False,encoding='utf-8-sig'); expanded.to_csv(out/'candidatos_ampliados.csv',index=False,encoding='utf-8-sig')
    paths=[source/'manifiesto.json',source/'ranking.csv',source/'drift_agrupado.csv',multi/'manifiesto.json',multi/'ranking.csv',multi/'drift_agrupado.csv']
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),origen_v31=source.name,origen_paso4=multi.name,fuentes=[dict(ruta=str(p),sha256=sha(p)) for p in paths],sha256_codigo=sha(Path(__file__)),sha256_train=a['sha256_train'],test_oficial_utilizado=False,objetivos=OBJECTIVES,resumen=summary)
    (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Paso 5 — Fronteras de Pareto','',f'Ejecución: {out.name}. V3.1: {source.name}. Paso 4: {multi.name}.','', 'Todos los objetivos se minimizan. A domina a B si no es peor en ninguno y es estrictamente mejor en al menos uno. Se usan valores CSV sin redondear. No hay ponderaciones ni promoción automática.','', '| Alcance | Objetivos | Candidatos no dominados |','|---|---|---|']
    for s in summary: lines.append(f"| {s['alcance']} | {', '.join(s['objetivos'])} | {', '.join(s['frontera'])} |")
    lines += ['', '## Limitaciones','La comparación ampliada integra seis RF del paso 4 y tres algoritmos base de V3.1 con escenarios individuales y controles coincidentes. No incluye XGBoost ni Gradient Boosting optimizados del paso 3: todavía no disponen de drift comparable. El estrés simultáneo solo se compara entre los seis RF. No se mezclan costos min-max de distintos conjuntos. Dominancia puntual no equivale a diferencia estadística concluyente. OOF retrospectivo de FD001; los escenarios son artificiales. No se usa el test oficial, no se entrena ni se publica ningún modelo.']
    (out/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    for s in summary: print(s['alcance'],s['analisis'],':',', '.join(s['frontera']))
    print('Resultados:',out); return out

def register(out,uri):
    import mlflow
    out=Path(out); meta=readj(out/'manifiesto.json'); mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_V32_Pareto')
    if not mlflow.search_runs(filter_string=f"tags.pareto_id = '{meta['id']}' AND attributes.status = 'FINISHED'").empty: print('Ya registrado.'); return
    with mlflow.start_run(run_name=meta['id']):
        mlflow.set_tags({'pareto_id':meta['id'],'protocolo':'OOF retrospectivo sin promoción ni entrenamiento'})
        mlflow.log_params({'origen_v31':meta['origen_v31'],'origen_paso4':meta['origen_paso4']}); mlflow.log_metrics({s['alcance']+'_'+s['analisis']+'_no_dominados':len(s['frontera']) for s in meta['resumen']}); mlflow.log_artifacts(str(out))
    print('MLflow: registro de análisis completado.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--run',type=Path); p.add_argument('--multi-run',type=Path); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); args=p.parse_args()
    if args.register_only: register(args.register_only,args.uri)
    else:
        if args.run is None: p.error('--run es obligatorio')
        result=run(args.root.resolve(),args.run,args.multi_run)
        if args.mlflow: register(result,args.uri)
