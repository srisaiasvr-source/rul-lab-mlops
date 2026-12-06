"""V3.2 paso 4. Ablación de aumento multisensor, exclusivamente datos de desarrollo."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, time, uuid, platform
import numpy as np
import pandas as pd
import sklearn, xgboost
from benchmark_fd001 import BASE, SEED, CAP, SENSORS, SHIFTS, NAMES, build, load_raw, get_features, predict, metrics, preds, sha
from benchmark_v31 import ranking, CRITERIA

RF=NAMES[1]
CANDIDATES={
 'RF base': ('base','ninguno',0.),
 'RF aumento V2': ('base','v2',1.),
 'RF optimizado': ('optimizado','ninguno',0.),
 'RF optimizado + V2': ('optimizado','v2',1.),
 'RF V3 multisensor 0.25': ('optimizado','multi',.25),
 'RF V3 multisensor 0.50': ('optimizado','multi',.50),
}
REF='RF optimizado'

def augment(tr,method,level,fold):
    if method=='ninguno': return tr.copy()
    if method=='v2':
        parts=[tr]
        for sensor,sign in [('sensor_9',1),('sensor_11',-1)]:
            x=tr.copy(); x[sensor]+=sign*tr[sensor].std(); parts.append(x)
        return pd.concat(parts,ignore_index=True)
    if method!='multi': raise ValueError(method)
    # Dos copias simétricas; un sesgo constante por motor y sensor, independiente entre sensores.
    ids=sorted(tr.unit.unique()); rng=np.random.default_rng(SEED+1000+fold)
    directions=rng.choice([-1.,1.],size=(len(ids),len(SENSORS)))
    delta=pd.DataFrame(directions,index=ids,columns=SENSORS)
    plus,minus=tr.copy(),tr.copy()
    for s in SENSORS:
        d=tr.unit.map(delta[s]).to_numpy()*float(tr[s].std())*level
        plus[s]=tr[s].to_numpy()+d; minus[s]=tr[s].to_numpy()-d
    return pd.concat([tr,plus,minus],ignore_index=True)

def evaluate(data,features,splits,choices,out,jobs=-1,B=10000,progress=print):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if not set(SENSORS).issubset(features): raise ValueError('Faltan sensores de la estrategia multisensor.')
    allp=[]; folds=[]; drift=[]; params=[]
    shifts=[float(s) for s in SHIFTS if s!=0]
    for f,(a,b) in enumerate(splits,1):
        tr,va=data.iloc[a],data.iloc[b]; y=va.rul_real.to_numpy()
        if set(tr.unit)&set(va.unit): raise ValueError('Fuga entre motores.')
        sd=tr[SENSORS].std()
        if not np.isfinite(sd).all() or (sd<=0).any(): raise ValueError('Desviación no válida en fold '+str(f))
        for name,(cfg,method,level) in CANDIDATES.items():
            progress(f'Fold {f}/{len(splits)} | {name}',flush=True) if progress is print else progress(f'Fold {f}/{len(splits)} | {name}')
            model=build(RF,jobs).set_params(**(choices[f] if cfg=='optimizado' else {}))
            t=time.perf_counter(); aug=augment(tr,method,level,f); model.fit(aug[features],aug.rul_real); elapsed=time.perf_counter()-t
            p=predict(model,va,features); m=metrics(y,p)
            q=preds(va,p,name,'oof_multisensor'); q['fold']=f; allp.append(q)
            folds.append(dict(fold=f,modelo=name,filas_originales=len(tr),filas_entrenamiento=len(aug),motores_train=tr.unit.nunique(),motores_val=va.unit.nunique(),segundos=elapsed,**m))
            params.append(dict(fold=f,modelo=name,estrategia=method,intensidad=level,parametros=json.dumps(model.get_params(),default=str,sort_keys=True)))
            # Exactamente los escenarios individuales V3.1. Se agrega un estrés simultáneo separado.
            scenarios=[('individual',s,h,[s]) for s in SENSORS for h in shifts]+[('simultaneo','TODOS',h,SENSORS) for h in [-1.,-.5,.5,1.]]
            for kind,s,h,sensors in scenarios:
                z=va.copy()
                for ss in sensors: z[ss]=z[ss]+h*sd[ss]
                p2=predict(model,z,features); mm=metrics(y,p2)
                drift.append(dict(fold=f,modelo=name,tipo=kind,sensor=s,desviaciones=h,n=len(y),sse=float(np.sum((p2-y)**2)),nasa_score=mm['nasa_score'],sobreestimaciones_gt30=mm['sobreestimaciones_gt30']))
    p=pd.concat(allp,ignore_index=True); ff=pd.DataFrame(folds); dd=pd.DataFrame(drift)
    if p.duplicated(['modelo','unit','cycle']).any() or len(p)!=len(data)*len(CANDIDATES): raise ValueError('Cobertura OOF incorrecta')
    ds=dd.groupby(['modelo','tipo','sensor','desviaciones'],as_index=False).agg(sse=('sse','sum'),n=('n','sum'),nasa_score=('nasa_score','sum'),sobreestimaciones_gt30=('sobreestimaciones_gt30','sum'))
    ds['rmse']=np.sqrt(ds.sse/ds.n); ds['nasa_score_por_fila']=ds.nasa_score/ds.n; ds['sobreestimacion_pct']=100*ds.sobreestimaciones_gt30/ds.n
    rows=[]; draws={}; units=sorted(data.unit.unique()); counts=np.random.default_rng(SEED).multinomial(len(units),np.full(len(units),1/len(units)),size=B)
    for name in CANDIDATES:
        q=p[p.modelo==name]; m=metrics(q.rul_real,q.rul_predicho); mask=ds.modelo==name
        ds.loc[mask,'delta_rmse_pct']=100*(ds.loc[mask,'rmse']/m['rmse']-1) if m['rmse'] else 0.
        ind=ds[mask & (ds.tipo=='individual')]; sim=ds[mask & (ds.tipo=='simultaneo')]; s14=ind[ind.sensor=='sensor_14']; f=ff[ff.modelo==name]
        rows.append(dict(modelo=name,**m,sobreestimacion_pct=100*m['sobreestimaciones_gt30']/m['n'],rmse_fold_sd=f.rmse.std(ddof=1),drift_medio_positivo_pct=ind.delta_rmse_pct.clip(lower=0).mean(),drift_max_pct=ind.delta_rmse_pct.max(),rmse_perturbado_medio=ind.rmse.mean(),rmse_perturbado_max=ind.rmse.max(),sensor14_medio_positivo_pct=s14.delta_rmse_pct.clip(lower=0).mean(),sensor14_rmse_max=s14.rmse.max(),simultaneo_rmse_max=sim.rmse.max(),segundos_total=f.segundos.sum()))
        g=q.assign(sq=q.error**2).groupby('unit').agg(n=('sq','size'),sse=('sq','sum')).reindex(units)
        if g.isna().any().any(): raise ValueError('Motores no alineados')
        draws[name]=np.sqrt((counts@g.sse.to_numpy())/(counts@g.n.to_numpy()))
    r=ranking(pd.DataFrame(rows)); point=r.set_index('modelo').rmse; comps=[]
    # Contrastes definidos a priori: cada candidato frente a RF optimizado, sin aumento.
    alpha=.05/(len(CANDIDATES)-1); 
    for name in CANDIDATES:
        if name==REF: continue
        d=draws[name]-draws[REF]; lo,hi=np.quantile(d,[.025,.975]); blo,bhi=np.quantile(d,[alpha/2,1-alpha/2]);
        comps.append(dict(modelo=name,referencia=REF,delta_rmse=point[name]-point[REF],ic95_inf=lo,ic95_sup=hi,ic_bonf_inf=blo,ic_bonf_sup=bhi,resultado_ajustado='Menor RMSE' if bhi<0 else 'Mayor RMSE' if blo>0 else 'No concluyente'))
    c=pd.DataFrame(comps)
    for name,frame in [('ranking',r),('metricas_folds',ff),('predicciones_oof',p),('drift_folds',dd),('drift_agrupado',ds),('comparacion_pareada',c),('configuraciones',pd.DataFrame(params))]: frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    return r,c,ds

def plots(out,r,c,ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name): fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight'); plt.close(fig)
    q=r.sort_values('rmse'); fig,ax=plt.subplots(figsize=(9,4)); ax.barh(q.modelo,q.rmse,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel('RMSE OOF limpio (ciclos)'); save(fig,'01_rmse')
    q=ds[ds.tipo=='individual'].pivot_table(index='modelo',columns='sensor',values='delta_rmse_pct',aggfunc=lambda x:x.clip(lower=0).mean()).reindex(CANDIDATES); fig,ax=plt.subplots(figsize=(9,4)); im=ax.imshow(q.to_numpy(),aspect='auto',cmap='YlOrRd'); ax.set_xticks(range(len(q.columns)),q.columns); ax.set_yticks(range(len(q.index)),q.index); fig.colorbar(im,ax=ax,label='Degradación positiva media (%)'); save(fig,'02_robustez')
    q=ds[(ds.tipo=='individual')&(ds.sensor=='sensor_14')]; fig,ax=plt.subplots(figsize=(8,4.5));
    for name in CANDIDATES:
        z=q[q.modelo==name]; x=np.r_[z.desviaciones.to_numpy(),0]; y=np.r_[z.rmse.to_numpy(),r.set_index('modelo').loc[name,'rmse']]; k=np.argsort(x); ax.plot(x[k],y[k],marker='o',label=name)
    ax.set_xlabel('Sesgo sensor 14 (DE del fold train)'); ax.set_ylabel('RMSE OOF (ciclos)'); ax.axvline(0,color='gray',linestyle='--'); ax.legend(fontsize=8); save(fig,'03_sensor14')
    fig,ax=plt.subplots(figsize=(9,4)); ax.axvline(0,color='gray',linestyle='--'); ax.hlines(c.modelo,c.ic_bonf_inf,c.ic_bonf_sup,color='#2563eb',lw=3); ax.scatter(c.delta_rmse,c.modelo,color='#2563eb'); ax.set_xlabel('RMSE candidato − RF optimizado (IC ajustado)'); save(fig,'04_diferencias')
    fig,ax=plt.subplots(figsize=(8,4.5)); q=r.sort_values('rmse'); ax.scatter(q.rmse,q.rmse_perturbado_max); 
    for _,z in q.iterrows(): ax.annotate(z.modelo,(z.rmse,z.rmse_perturbado_max),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('RMSE limpio'); ax.set_ylabel('Peor RMSE bajo drift individual'); save(fig,'05_compromiso')

def locate(root,source):
    matches=[]
    for p in (root/'benchmark_v32_paso3_resultados').glob('*'):
        if (p/'manifiesto.json').is_file():
            m=json.loads((p/'manifiesto.json').read_text(encoding='utf-8'))
            if m.get('origen_v31')==source.name and m.get('sha256_origen')==sha(source/'manifiesto.json'): matches.append(p)
    if not matches: raise FileNotFoundError('No se encontró una ejecución del paso 3 compatible con V3.1. Usa --opt-run.')
    return sorted(matches)[-1]

def run(root,source,opt,jobs,B):
    root=Path(root); source=Path(source); opt=Path(opt) if opt else locate(root,source); old=json.loads((source/'manifiesto.json').read_text(encoding='utf-8')); om=json.loads((opt/'manifiesto.json').read_text(encoding='utf-8')); path=root/'train_FD001.txt'; features,origin=get_features(root); motor=Path(__file__).with_name('benchmark_fd001.py')
    if old['sha256_train']!=sha(path) or om['sha256_train']!=sha(path) or old['features']!=features or om['features']!=features or old.get('sha256_motor')!=sha(motor) or om.get('sha256_motor')!=sha(motor) or om.get('sha256_origen')!=sha(source/'manifiesto.json'): raise ValueError('Dataset, variables, código o procedencia no coinciden.')
    data=load_raw(path); data['rul_real']=(data.groupby('unit').cycle.transform('max')-data.cycle).clip(upper=CAP)
    if len(data)!=20631 or sorted(data.unit.unique())!=list(range(1,101)): raise ValueError('FD001 original requerido')
    splits=[]; seen=[]; ids=set(data.unit.unique()); choices={}; choice=pd.read_csv(opt/'selecciones.csv'); trials=pd.read_csv(opt/'busqueda_interna.csv')
    for f,(a,b) in enumerate(zip(old['particiones'],om['particiones']),1):
        tr=set(a['motores_train']); va=set(a['motores_val']); seen.extend(va)
        if tr&va or tr|va!=ids or tr!=set(b['motores_train']) or va!=set(b['motores_val']): raise ValueError('Particiones incompatibles')
        for inner in b['internas']:
            it=set(inner['train']); iv=set(inner['val']);
            if it&iv or it|iv!=tr: raise ValueError('Fold interno inválido')
        q=choice[(choice.modelo==RF)&(choice.fold_externo==f)]; ss=trials[(trials.modelo==RF)&(trials.fold_externo==f)].sort_values(['rmse_interno','mae_interno','config_id']);
        if len(q)!=1 or ss.empty or int(q.iloc[0].config_id)!=int(ss.iloc[0].config_id): raise ValueError('Configuración interna no verificable')
        cfg=json.loads(q.iloc[0].parametros); grid=om['grid'][RF]; idx=int(q.iloc[0].config_id)
        if cfg!=grid[idx]: raise ValueError('Parámetros no coinciden con búsqueda')
        choices[f]=cfg; splits.append((np.flatnonzero(data.unit.isin(tr)),np.flatnonzero(data.unit.isin(va))))
    if len(splits)!=len(old['particiones']) or len(splits)!=len(om['particiones']) or len(seen)!=len(ids) or set(seen)!=ids: raise ValueError('Cobertura externa inválida')
    out=root/'benchmark_v32_paso4_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    r,c,ds=evaluate(data,features,splits,choices,out,jobs,B); plots(out,r,c,ds)
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),origen_v31=source.name,origen_paso3=opt.name,sha256_v31=sha(source/'manifiesto.json'),sha256_paso3=sha(opt/'manifiesto.json'),sha256_selecciones=sha(opt/'selecciones.csv'),sha256_train=sha(path),sha256_codigo=sha(Path(__file__)),sha256_motor=sha(motor),features=features,fuente_features=origin,seed=SEED,folds=len(splits),bootstrap=B,particiones=old['particiones'],candidatos=CANDIDATES,configuraciones_rf_por_fold=choices,sensores=SENSORS,shifts_individuales=[s for s in SHIFTS if s!=0],pesos=CRITERIA,test_oficial_utilizado=False,versiones=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__))
    lines=['# V3.2 Paso 4 — Aumento multisensor','',f'Ejecución: {out.name} · V3.1: {source.name} · Paso 3: {opt.name}.','', '## Protocolo','Seis candidatos RF, mismos folds externos. Configuración optimizada por fold recuperada exclusivamente de la búsqueda interna del paso 3. Aumento V2: +1 DE S9 y −1 DE S11 en dos copias separadas. Multisensor: dos copias simétricas con sesgos de ±0.25 o ±0.50 DE por motor y sensor, sin modificar etiquetas. Todas las estadísticas provienen del train del fold. Tres copias totales contando originales en todos los candidatos aumentados.','', '| Modelo | RMSE | NASA/fila | Sobreest. >30 % | Drift medio positivo % | RMSE máximo perturbado | S14 máximo | Costo |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,a in r.iterrows(): lines.append(f'| {a.modelo} | {a.rmse:.4f} | {a.nasa_score_por_fila:.4f} | {a.sobreestimacion_pct:.2f} | {a.drift_medio_positivo_pct:.2f} | {a.rmse_perturbado_max:.4f} | {a.sensor14_rmse_max:.4f} | {a.costo_multicriterio:.2f} |')
    lines+=['','## Interpretación',f"Menor RMSE limpio: {r.loc[r.rmse.idxmin(),'modelo']}. Menor peor RMSE individual: {r.loc[r.rmse_perturbado_max.idxmin(),'modelo']}. Menor costo entre estos seis candidatos: {r.iloc[0].modelo}. No se promueve automáticamente ningún modelo.",'','## Limitaciones',f'Análisis retrospectivo y exploratorio del mismo FD001, sin test oficial. Los candidatos de aumento se definen después de observar análisis anteriores, por tanto su ranking no es confirmación independiente. Bootstrap de {B} remuestras por motor sobre OOF fijo; ajuste Bonferroni de cinco contrastes contra RF optimizado, sin incorporar toda la incertidumbre del reentrenamiento. Las perturbaciones son artificiales, no fallas mecánicas. Las etiquetas no cambian; la validez física del aumento no está demostrada. El estrés simultáneo es separado del ranking para mantener escenarios comparables con V3.1. El costo min-max se recalcula en este conjunto de seis candidatos y no se compara directamente con costos previos. No se genera ni reemplaza un modelo desplegable: cada fold entrena un modelo distinto.']
    (out/'informe.md').write_text('\n'.join(lines),encoding='utf-8'); (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); print(r[['modelo','rmse','drift_medio_positivo_pct','sensor14_rmse_max','costo_multicriterio']].to_string(index=False)); print('Resultados:',out); return out

def register(out,uri):
    import mlflow
    out=Path(out); meta=json.loads((out/'manifiesto.json').read_text(encoding='utf-8')); r=pd.read_csv(out/'ranking.csv')
    mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_V32_Multisensor')
    for i,name in enumerate(CANDIDATES):
        slug='rf_'+str(i); old=mlflow.search_runs(filter_string=f"tags.benchmark_id = '{meta['id']}' AND tags.candidato = '{slug}' AND attributes.status = 'FINISHED'")
        if not old.empty: continue
        a=r[r.modelo==name].iloc[0]; cfg,method,level=CANDIDATES[name]
        with mlflow.start_run(run_name=f'{slug}_{meta["id"]}'):
            mlflow.set_tags({'benchmark_id':meta['id'],'candidato':slug,'modelo':name,'protocolo':'OOF retrospectivo, sin test oficial ni promoción'})
            mlflow.log_params(dict(configuracion=cfg,estrategia=method,intensidad=level,seed=SEED,folds=meta['folds'],origen_paso3=meta['origen_paso3']))
            mlflow.log_metrics({k:float(a[k]) for k in ['rmse','mae','r2','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct','rmse_perturbado_max','sensor14_rmse_max','costo_multicriterio']}); mlflow.log_artifacts(str(out),artifact_path='multisensor')
    print('Registro MLflow completado.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--run',type=Path); p.add_argument('--opt-run',type=Path); p.add_argument('--jobs',type=int,default=-1); p.add_argument('--bootstrap',type=int,default=10000); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); a=p.parse_args()
    if a.bootstrap<1000: p.error('--bootstrap debe ser >=1000')
    if not a.register_only and not a.run: p.error('Indica --run con la ejecución V3.1')
    out=a.register_only or run(a.root,a.run,a.opt_run,a.jobs,a.bootstrap)
    if a.mlflow or a.register_only: register(out,a.uri)
