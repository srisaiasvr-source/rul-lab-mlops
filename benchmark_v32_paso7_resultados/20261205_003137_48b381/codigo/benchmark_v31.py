"""RUL Lab V3.1: evaluación complementaria agrupada por motor, sin leer test oficial."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, platform, uuid
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.model_selection import GroupKFold
from benchmark_fd001 import (BASE, NAMES, SLUGS, SENSORS, SHIFTS, SEED, CAP,
                             load_raw, get_features, fit, predict, preds, metrics, sha)

CRITERIA = {'rmse': .40, 'nasa_score_por_fila': .30, 'sobreestimacion_pct': .20, 'drift_medio_positivo_pct': .10}
REF = NAMES[4]


def ranking(df, weights=CRITERIA):
    """Min-max de costos: 0 mejor, 100 peor. Pesos relativos normalizados."""
    if set(weights) != set(CRITERIA) or any(not np.isfinite(v) or v<0 for v in weights.values()) or sum(weights.values())<=0:
        raise ValueError('Pesos inválidos.')
    out=df.copy(); total=sum(weights.values()); out['costo_multicriterio']=0.
    for k,w in weights.items():
        x=out[k].astype(float); span=x.max()-x.min()
        out['costo_'+k]=(x-x.min())/span*100 if span>0 else 0.
        out['costo_multicriterio']+=out['costo_'+k]*w/total
    out=out.sort_values(['costo_multicriterio','rmse','modelo']).reset_index(drop=True)
    out.insert(0,'ranking',np.arange(1,len(out)+1)); return out


def bootstrap_engines(p, B=2000, seed=42):
    """Muestreo pareado de motores completos de predicciones OOF fijas."""
    p=p.copy(); e=p.error.to_numpy(); p['sq']=e**2; p['abs']=abs(e); p['nasa']=np.expm1(np.where(e<0,-e/13,e/10)); p['over']=(e>30).astype(int)
    units=sorted(p.unit.unique()); rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(units),np.full(len(units),1/len(units)),size=B)
    draws={}; points={}; cis=[]; diffs=[]
    for name in NAMES:
        g=p[p.modelo==name].groupby('unit').agg(n=('error','size'),sq=('sq','sum'),mae=('abs','sum'),nasa_score_por_fila=('nasa','sum'),sobreestimacion_pct=('over','sum')).reindex(units)
        if g.isna().any().any(): raise ValueError('Motores no alineados entre modelos')
        n=counts@g.n.to_numpy(); d={}; t={}
        for k,col in [('rmse','sq'),('mae','mae'),('nasa_score_por_fila','nasa_score_por_fila'),('sobreestimacion_pct','sobreestimacion_pct')]:
            v=counts@g[col].to_numpy()/n; point=g[col].sum()/g.n.sum()
            if k=='rmse': v=np.sqrt(v); point=np.sqrt(point)
            if k=='sobreestimacion_pct': v=v*100; point*=100
            lo,hi=np.quantile(v,[.025,.975]); d[k]=v; t[k]=float(point)
            cis.append(dict(modelo=name,metrica=k,estimacion=point,ic95_inf=lo,ic95_sup=hi))
        draws[name]=d; points[name]=t
    for name in NAMES:
        if name==REF: continue
        for k in draws[name]:
            v=draws[REF][k]-draws[name][k]; lo,hi=np.quantile(v,[.025,.975])
            diffs.append(dict(referencia=REF,comparador=name,metrica=k,diferencia=points[REF][k]-points[name][k],ic95_inf=lo,ic95_sup=hi,excluye_cero=bool(lo>0 or hi<0)))
    return pd.DataFrame(cis),pd.DataFrame(diffs)


def evaluate(data,features,out,folds=5,B=2000,jobs=-1,progress=print):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    sensors=[s for s in SENSORS if s in features]; shifts=[s for s in SHIFTS if s!=0]
    if not sensors: raise ValueError('Faltan sensores de drift previstos.')
    p=[]; scores=[]; dr=[]; partitions=[]; params={}
    for f,(it,iv) in enumerate(GroupKFold(n_splits=folds).split(data,groups=data.unit),1):
        tr=data.iloc[it]; va=data.iloc[iv]; ids=sorted(map(int,tr.unit.unique())); vid=sorted(map(int,va.unit.unique()))
        assert not set(ids)&set(vid)
        partitions.append(dict(fold=f,motores_train=ids,motores_val=vid))
        for name in NAMES:
            progress(f'Fold {f}/{folds} | {name}')
            model,secs=fit(name,tr,features,jobs); params[name]=model.get_params(); y=va.rul_real.to_numpy(); pp=predict(model,va,features)
            frame=preds(va,pp,name,'oof'); frame['fold']=f; p.append(frame)
            m=metrics(y,pp); scores.append(dict(fold=f,modelo=name,motores_train=len(ids),motores_val=len(vid),segundos=secs,**m))
            for sensor in sensors:
                sd=float(tr[sensor].std())
                for shift in shifts:
                    z=va.copy(); z[sensor]+=shift*sd; q=predict(model,z,features); mm=metrics(y,q)
                    dr.append(dict(fold=f,modelo=name,sensor=sensor,desviaciones=shift,n=len(y),sse=float(np.sum((q-y)**2)),rmse=mm['rmse'],nasa_score=mm['nasa_score'],delta_rmse_pct=(mm['rmse']/m['rmse']-1)*100 if m['rmse'] else 0))
    p=pd.concat(p,ignore_index=True); scores=pd.DataFrame(scores); dr=pd.DataFrame(dr)
    if p.duplicated(['modelo','unit','cycle']).any() or len(p)!=len(data)*len(NAMES): raise RuntimeError('Cobertura OOF inválida.')
    ds=dr.groupby(['modelo','sensor','desviaciones'],as_index=False).agg(sse=('sse','sum'),n=('n','sum'),nasa_score=('nasa_score','sum'))
    ds['rmse']=np.sqrt(ds.sse/ds.n); summary=[]
    for name in NAMES:
        q=p[p.modelo==name]; m=metrics(q.rul_real,q.rul_predicho); base=m['rmse']; mask=ds.modelo==name
        ds.loc[mask,'delta_rmse_pct']=(ds.loc[mask,'rmse']/base-1)*100 if base else 0
        d=ds.loc[mask,'delta_rmse_pct']; s=scores[scores.modelo==name]
        summary.append(dict(modelo=name,**m,sobreestimacion_pct=100*m['sobreestimaciones_gt30']/m['n'],rmse_fold_media=s.rmse.mean(),rmse_fold_sd=s.rmse.std(ddof=1),drift_medio_positivo_pct=d.clip(lower=0).mean(),drift_max_pct=d.max(),segundos_total=s.segundos.sum()))
    r=ranking(pd.DataFrame(summary)); ci,diff=bootstrap_engines(p,B,SEED)
    for name,df in [('ranking',r),('metricas_folds',scores),('predicciones_oof',p),('drift_folds',dr),('drift_agrupado',ds),('intervalos',ci),('diferencias_pareadas',diff)]: df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    return r,ci,diff,ds,partitions,params


def plots(out,r,ci,diff,ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g=out/'graficos'; g.mkdir(exist_ok=True)
    def save(fig,n): fig.tight_layout(); fig.savefig(g/(n+'.png'),dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.barh(r.modelo,r.costo_multicriterio,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel('Costo multicriterio (0–100; menor es mejor)'); save(fig,'01_ranking')
    q=ci[ci.metrica=='rmse'].sort_values('estimacion'); fig,ax=plt.subplots(figsize=(9,4)); ax.hlines(q.modelo,q.ic95_inf,q.ic95_sup,color='#2563eb',lw=2); ax.scatter(q.estimacion,q.modelo,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel('RMSE OOF e IC bootstrap 95% (ciclos)'); save(fig,'02_rmse_ic95')
    q=diff[diff.metrica=='rmse']; fig,ax=plt.subplots(figsize=(9,4)); ax.hlines(q.comparador,q.ic95_inf,q.ic95_sup,color='#7c3aed',lw=2); ax.scatter(q.diferencia,q.comparador,color='#7c3aed'); ax.axvline(0,color='gray',linestyle='--'); ax.set_xlabel('RMSE RF V2 − comparador (ciclos)'); save(fig,'03_diferencias_pareadas')
    q=ds.pivot_table(index='modelo',columns='sensor',values='delta_rmse_pct',aggfunc=lambda v:v.clip(lower=0).mean()).reindex(NAMES); fig,ax=plt.subplots(figsize=(8,4)); im=ax.imshow(q.to_numpy(),aspect='auto',cmap='YlOrRd'); ax.set_xticks(range(len(q.columns)),q.columns); ax.set_yticks(range(len(q.index)),q.index); fig.colorbar(im,ax=ax,label='Degradación positiva media (%)'); save(fig,'04_robustez_sensores')
    q=pd.read_csv(out/'metricas_folds.csv'); fig,ax=plt.subplots(figsize=(9,4)); ax.boxplot([q[q.modelo==n].rmse for n in NAMES]); ax.set_xticks(range(1,len(NAMES)+1),NAMES,rotation=20,ha='right'); ax.set_ylabel('RMSE por fold (ciclos)'); save(fig,'05_variacion_folds')


def report(r,diff,meta):
    w=r.iloc[0]; best=r.loc[r.rmse.idxmin()]; rv=r[r.modelo==REF].iloc[0]
    lines=['# RUL Lab V3.1 — Informe de evaluación complementaria','',f"Ejecución: {meta['id']} · {meta['fecha_utc']}", '', '## Protocolo',f"GroupKFold de {meta['folds']} particiones sobre {meta['motores']} motores del archivo train. Todos los ciclos de un motor quedan en un único fold de validación. Las 17 variables se mantienen fijas según el proyecto; el aumento V2 y las desviaciones se calculan solo con datos del fold de entrenamiento. RUL y predicciones limitados a 0–125 ciclos. No se usa el test oficial para esta evaluación.", '', '## Resultados','', '| Modelo | RMSE OOF | MAE | R² | NASA/fila | Sobreestimación >30 (%) | Degradación media positiva (%) | Costo |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,a in r.iterrows(): lines.append(f"| {a.modelo} | {a.rmse:.4f} | {a.mae:.4f} | {a.r2:.4f} | {a.nasa_score_por_fila:.4f} | {a.sobreestimacion_pct:.2f} | {a.drift_medio_positivo_pct:.2f} | {a.costo_multicriterio:.2f} |")
    lines += ['', '## Justificación de selección',f"Con el criterio primario de RMSE OOF, el menor error corresponde a **{best.modelo}** ({best.rmse:.4f} ciclos). Con los pesos ilustrativos fijos del análisis multicriterio (40% RMSE, 30% NASA Score por fila, 20% tasa de sobreestimación superior a 30 ciclos y 10% degradación positiva media frente a drift), el menor costo corresponde a **{w.modelo}** ({w.costo_multicriterio:.2f}/100). Random Forest con aumento V2 ocupa el puesto {int(rv.ranking)} y tiene RMSE {rv.rmse:.4f}. Los dos criterios pueden producir recomendaciones distintas; no se cambia el modelo original.", '', '## Comparación pareada de RMSE', '| Comparador | RF V2 − comparador | IC 95% inferior | IC 95% superior |','|---|---:|---:|---:|']
    for _,a in diff[diff.metrica=='rmse'].iterrows(): lines.append(f"| {a.comparador} | {a.diferencia:.4f} | {a.ic95_inf:.4f} | {a.ic95_sup:.4f} |")
    lines += ['', '## Limitaciones',f"Bootstrap pareado de {meta['bootstrap']} remuestras de motores completos sobre predicciones fuera de muestra (OOF) fijas; no reentrena en cada remuestra ni incorpora toda la incertidumbre del ajuste. Intervalos percentiles individuales sin corrección por comparaciones múltiples: exploratorios. Métricas agregadas por fila (motores con más ciclos pesan más); NASA Score por fila se usa para facilitar comparaciones. Drift: perturbaciones sintéticas individuales, no fallas físicas. Los pesos y normalización min-max son decisiones analíticas propuestas después del estudio original, no umbrales certificados. Selección de variables original fija; no se rehace dentro de folds. Los resultados de FD001 ya eran conocidos: este análisis no es confirmación independiente ni valida seguridad operacional real. No se modifica el modelo V2 ni su evidencia histórica.", '']
    return '\n'.join(lines)


def run(root=BASE,folds=5,B=2000,jobs=-1):
    root=Path(root); features,source=get_features(root); data=load_raw(root/'train_FD001.txt')
    if len(data)!=20631 or sorted(data.unit.unique())!=list(range(1,101)): raise ValueError('Se requiere train_FD001.txt original (20631 filas, 100 motores).')
    data['rul_real']=(data.groupby('unit').cycle.transform('max')-data.cycle).clip(upper=CAP)
    out=root/'benchmark_v31_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    r,ci,diff,ds,parts,params=evaluate(data,features,out,folds,B,jobs)
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),folds=folds,bootstrap=B,motores=100,filas=len(data),seed=SEED,rul_max=CAP,features=features,fuente_features=source,particiones=parts,parametros=params,pesos=CRITERIA,ganador_rmse=r.loc[r.rmse.idxmin(),'modelo'],ganador_multicriterio=r.iloc[0].modelo,versiones=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__),sha256_train=sha(root/'train_FD001.txt'),sha256_codigo=sha(Path(__file__)),sha256_motor=sha(Path(__file__).with_name('benchmark_fd001.py')),test_oficial_utilizado=False)
    plots(out,r,ci,diff,ds); (out/'informe_cientifico.md').write_text(report(r,diff,meta),encoding='utf-8'); (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8'); print(r[['modelo','rmse','costo_multicriterio']].to_string(index=False)); print('Resultados:',out); return out


def register(out,uri):
    import mlflow
    out=Path(out); meta=json.loads((out/'manifiesto.json').read_text(encoding='utf-8')); r=pd.read_csv(out/'ranking.csv'); f=pd.read_csv(out/'metricas_folds.csv')
    mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_Benchmark_V31')
    for _,a in r.iterrows():
        slug=SLUGS[a.modelo]; existing=mlflow.search_runs(filter_string=f"tags.benchmark_id = '{meta['id']}' AND tags.modelo_slug = '{slug}' AND attributes.status = 'FINISHED'")
        if not existing.empty: continue
        with mlflow.start_run(run_name=f'{slug}_{meta["id"]}'):
            mlflow.set_tags({'benchmark_id':meta['id'],'modelo_slug':slug,'modelo':a.modelo,'protocolo':'GroupKFold OOF exploratorio; no test oficial'})
            mlflow.log_params({'folds':meta['folds'],'seed':meta['seed'],'bootstrap':meta['bootstrap'],**{f'peso_{k}':v for k,v in meta['pesos'].items()},**{f'model_{k}':str(v)[:500] for k,v in meta['parametros'][a.modelo].items()}})
            for k in ['rmse','mae','r2','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct','costo_multicriterio','rmse_fold_sd']: mlflow.log_metric(k,float(a[k]))
            for _,z in f[f.modelo==a.modelo].iterrows(): mlflow.log_metric('rmse_fold',float(z.rmse),step=int(z.fold))
            mlflow.log_artifacts(str(out),artifact_path='benchmark_v31')
    print('Registro MLflow V3.1 completado.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--folds',type=int,default=5,choices=[3,5,10]); p.add_argument('--bootstrap',type=int,default=2000); p.add_argument('--jobs',type=int,default=-1); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); a=p.parse_args()
    if a.bootstrap<100: p.error('--bootstrap debe ser >=100')
    out=a.register_only or run(a.root,a.folds,a.bootstrap,a.jobs)
    if a.mlflow or a.register_only: register(out,a.uri)
