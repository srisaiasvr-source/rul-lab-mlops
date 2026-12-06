"""V3.2 paso 3: búsqueda anidada por motor, sin test oficial ni cambios a modelos originales."""
from pathlib import Path
import argparse, json, uuid, time, platform, itertools
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.model_selection import GroupKFold
from benchmark_fd001 import BASE, NAMES, SEED, CAP, build, load_raw, get_features, predict, metrics, preds, sha

FAMILIES = NAMES[1:4]
# Cada búsqueda incluye la configuración fija V3.1 (base, sin cambios).
GRID = {
 FAMILIES[0]: [{}, {'max_depth':12,'min_samples_leaf':4,'max_features':.75}, {'max_depth':20,'min_samples_leaf':2,'max_features':.75}, {'n_estimators':300,'min_samples_leaf':4,'max_features':1.0}],
 FAMILIES[1]: [{}, {'n_estimators':150,'learning_rate':.05,'max_depth':2}, {'n_estimators':300,'learning_rate':.03,'max_depth':3}, {'n_estimators':200,'learning_rate':.05,'max_depth':4,'subsample':.8}],
 FAMILIES[2]: [{}, {'n_estimators':150,'learning_rate':.05,'max_depth':3,'min_child_weight':3}, {'n_estimators':300,'learning_rate':.03,'max_depth':4,'subsample':.8,'colsample_bytree':.8}, {'n_estimators':200,'learning_rate':.05,'max_depth':5,'min_child_weight':5,'reg_lambda':5}],
}

def make(name, params, jobs): return build(name,jobs).set_params(**params)

def inner_search(name,tr,features,inner,jobs,grid,progress,fold):
    splits=list(GroupKFold(n_splits=inner).split(tr,groups=tr.unit)); rows=[]; all_scores=[]
    for idx,params in enumerate(grid):
        sse=0.; n=0; times=0.; maes=0.
        progress(f'Externo {fold} | {name} | configuración {idx+1}/{len(grid)}')
        for k,(a,b) in enumerate(splits,1):
            t,v=tr.iloc[a],tr.iloc[b]; assert not set(t.unit)&set(v.unit)
            m=make(name,params,jobs); start=time.perf_counter(); m.fit(t[features],t.rul_real); elapsed=time.perf_counter()-start
            p=predict(m,v,features); e=p-v.rul_real.to_numpy(); ss=float(e@e); ab=float(abs(e).sum()); sse+=ss; maes+=ab; n+=len(e); times+=elapsed
            rows.append(dict(fold_externo=fold,modelo=name,config_id=idx,fold_interno=k,rmse=float(np.sqrt(ss/len(e))),mae=ab/len(e),n=len(e),segundos=elapsed))
        all_scores.append(dict(fold_externo=fold,modelo=name,config_id=idx,rmse_interno=float(np.sqrt(sse/n)),mae_interno=maes/n,segundos=times,parametros=json.dumps(params,sort_keys=True)))
    best=min(all_scores,key=lambda x:(x['rmse_interno'],x['mae_interno'],x['config_id']))['config_id']
    for r in all_scores: r['seleccionado']=r['config_id']==best
    return best, rows, all_scores

def evaluate(data,features,out,outer_splits,inner=3,jobs=-1,grid=None,B=10000,progress=print):
    grid=GRID if grid is None else grid
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    pred=[]; folds=[]; searches=[]; search_folds=[]; choices=[]; partitions=[]
    for f,(a,b) in enumerate(outer_splits,1):
        tr,va=data.iloc[a],data.iloc[b]; ti=sorted(map(int,tr.unit.unique())); vi=sorted(map(int,va.unit.unique())); assert not set(ti)&set(vi)
        inner_ids=[dict(fold=k,train=sorted(map(int,tr.iloc[it].unit.unique())),val=sorted(map(int,tr.iloc[iv].unit.unique()))) for k,(it,iv) in enumerate(GroupKFold(n_splits=inner).split(tr,groups=tr.unit),1)]
        partitions.append(dict(fold=f,motores_train=ti,motores_val=vi,internas=inner_ids))
        for name in FAMILIES:
            configs=grid[name]; best,rr,ss=inner_search(name,tr,features,inner,jobs,configs,progress,f); searches.extend(ss); search_folds.extend(rr)
            choices.append(dict(fold_externo=f,modelo=name,config_id=best,parametros=json.dumps(configs[best],sort_keys=True),rmse_interno=ss[best]['rmse_interno'],rmse_interno_base=ss[0]['rmse_interno']))
            predictions={}
            for variant,idx in [('base',0),('optimizado',best)]:
                # Refit solo en el train externo; val externa jamás participa en selección.
                if idx not in predictions:
                    m=make(name,configs[idx],jobs); t=time.perf_counter(); m.fit(tr[features],tr.rul_real); elapsed=time.perf_counter()-t
                    predictions[idx]=(predict(m,va,features),elapsed)
                p,elapsed=predictions[idx]; label=name+' | '+variant
                q=preds(va,p,label,'oof_anidado'); q['fold']=f; q['familia']=name; q['variante']=variant; pred.append(q)
                folds.append(dict(fold=f,modelo=name,variante=variant,config_id=idx,segundos_ajuste=elapsed,**metrics(va.rul_real,p)))
    pred=pd.concat(pred,ignore_index=True); folds=pd.DataFrame(folds)
    if pred.duplicated(['familia','variante','unit','cycle']).any() or len(pred)!=len(data)*len(FAMILIES)*2: raise RuntimeError('Cobertura OOF no válida.')
    summary=[]; comparisons=[]; units=sorted(data.unit.unique()); rng=np.random.default_rng(SEED); counts=rng.multinomial(len(units),np.full(len(units),1/len(units)),size=B)
    draws={}; points={}
    for (name,variant),q in pred.groupby(['familia','variante'],sort=False):
        m=metrics(q.rul_real,q.rul_predicho); ff=folds[(folds.modelo==name)&(folds.variante==variant)]; summary.append(dict(modelo=name,variante=variant,**m,sobreestimacion_pct=100*m['sobreestimaciones_gt30']/m['n'],rmse_fold_sd=ff.rmse.std(ddof=1)))
        q=q.assign(sq=q.error**2); g=q.groupby('unit').agg(n=('sq','size'),sse=('sq','sum')).reindex(units)
        if g.isna().any().any(): raise RuntimeError('Motores OOF no alineados')
        draws[name,variant]=np.sqrt((counts@g.sse.to_numpy())/(counts@g.n.to_numpy())); points[name,variant]=m['rmse']
    for name in FAMILIES:
        d=draws[name,'optimizado']-draws[name,'base']; lo,hi=np.quantile(d,[.025,.975]); blo,bhi=np.quantile(d,[.05/6,1-.05/6]); delta=points[name,'optimizado']-points[name,'base']
        comparisons.append(dict(modelo=name,rmse_base=points[name,'base'],rmse_optimizado=points[name,'optimizado'],delta_rmse=delta,mejora_pct=-100*delta/points[name,'base'] if points[name,'base'] else 0,ic95_inf=lo,ic95_sup=hi,ic_bonf_inf=blo,ic_bonf_sup=bhi,resultado_ajustado='Mejora observada' if bhi<0 else 'Empeoramiento observado' if blo>0 else 'No concluyente'))
    summary=pd.DataFrame(summary); comp=pd.DataFrame(comparisons); choices=pd.DataFrame(choices); searches=pd.DataFrame(searches); search_folds=pd.DataFrame(search_folds)
    for name,q in [('resumen',summary),('comparacion_base_optimizado',comp),('metricas_folds',folds),('predicciones_oof',pred),('selecciones',choices),('busqueda_interna',searches),('metricas_internas',search_folds)]: q.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    return summary,comp,choices,partitions

def plots(out,summary,comp,choices):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name): fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight'); plt.close(fig)
    q=summary.pivot(index='modelo',columns='variante',values='rmse').reindex(FAMILIES); ax=q[['base','optimizado']].plot.bar(figsize=(8,4),rot=0,color=['#64748b','#2563eb']); ax.set_ylabel('RMSE OOF externo (ciclos)'); ax.set_xlabel(''); ax.legend(['Base','Optimizado']); save(ax.figure,'01_rmse_anidado')
    fig,ax=plt.subplots(figsize=(8,3.6)); ax.axvline(0,color='gray',linestyle='--'); ax.hlines(comp.modelo,comp.ic_bonf_inf,comp.ic_bonf_sup,color='#2563eb',lw=3); ax.scatter(comp.delta_rmse,comp.modelo,color='#2563eb'); ax.set_xlabel('RMSE optimizado − base (IC Bonferroni; ciclos)'); save(fig,'02_diferencias')
    q=pd.crosstab(choices.modelo,choices.config_id).reindex(FAMILIES).fillna(0); ax=q.plot.bar(stacked=True,rot=0,figsize=(8,4)); ax.set_ylabel('Particiones externas'); ax.set_xlabel(''); ax.legend(title='Configuración'); save(ax.figure,'03_selecciones')

def run(root,source,inner,jobs,B):
    root=Path(root); source=Path(source); old=json.loads((source/'manifiesto.json').read_text(encoding='utf-8')); path=root/'train_FD001.txt'; features,origin=get_features(root)
    if old['sha256_train']!=sha(path) or old['features']!=features: raise ValueError('El dataset o las variables no coinciden con V3.1.')
    if old.get('sha256_motor') and old['sha256_motor']!=sha(Path(__file__).with_name('benchmark_fd001.py')): raise ValueError('benchmark_fd001.py difiere del usado en V3.1; restaura esa versión para mantener la comparación.')
    data=load_raw(path); data['rul_real']=(data.groupby('unit').cycle.transform('max')-data.cycle).clip(upper=CAP)
    if len(data)!=20631 or sorted(data.unit.unique())!=list(range(1,101)): raise ValueError('Se requiere FD001 original de 100 motores y 20631 filas.')
    splits=[]; seen=[]; all_ids=set(data.unit.unique())
    for part in old['particiones']:
        tr=set(part['motores_train']); va=set(part['motores_val']); seen.extend(va)
        if tr&va or tr|va!=all_ids: raise ValueError('Partición V3.1 inválida')
        splits.append((np.flatnonzero(data.unit.isin(tr)),np.flatnonzero(data.unit.isin(va))))
    if len(seen)!=len(all_ids) or set(seen)!=all_ids: raise ValueError('Cobertura externa V3.1 inválida')
    out=root/'benchmark_v32_paso3_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    summary,comp,choices,partitions=evaluate(data,features,out,splits,inner,jobs,B=B); plots(out,summary,comp,choices)
    meta=dict(id=out.name,fecha_utc=datetime.now(timezone.utc).isoformat(),origen_v31=source.name,sha256_origen=sha(source/'manifiesto.json'),sha256_train=sha(path),sha256_codigo=sha(Path(__file__)),sha256_motor=sha(Path(__file__).with_name('benchmark_fd001.py')),features=features,fuente_features=origin,seed=SEED,folds_externos=len(splits),folds_internos=inner,bootstrap=B,grid=GRID,particiones=partitions,test_oficial_utilizado=False,versiones=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__))
    lines=['# V3.2 Paso 3 — Optimización anidada','',f'Ejecución: {out.name}; origen V3.1: {source.name}.','',f'**Protocolo:** {len(splits)} folds externos originales por motor, {inner} internos por motor; cuatro configuraciones por familia (incluida base). Selección por RMSE interno agrupado por filas, desempate MAE y orden fijo. Evaluación externa OOF sin test oficial.','', '| Modelo | RMSE base | RMSE optimizado | Delta | IC ajustado | Resultado |','|---|---:|---:|---:|---|---|']
    for _,r in comp.iterrows(): lines.append(f'| {r.modelo} | {r.rmse_base:.4f} | {r.rmse_optimizado:.4f} | {r.delta_rmse:+.4f} | [{r.ic_bonf_inf:.4f}, {r.ic_bonf_sup:.4f}] | {r.resultado_ajustado} |')
    lines+=['','**Interpretación:** delta negativo favorece optimización. No se promociona automáticamente ningún modelo. Las configuraciones seleccionadas pueden variar por fold; no equivalen a un único modelo final entrenado.','',f'**Limitaciones:** búsqueda pequeña, no exhaustiva. Bootstrap pareado de {B} remuestras por motor sobre predicciones externas fijas, con corrección aproximada de Bonferroni para tres contrastes (IC 98.33% individuales); no incluye toda la incertidumbre del reentrenamiento. Variables originales fijas, sin repetir su selección. Evaluación retrospectiva del mismo FD001, no confirmación independiente. No se evalúa aumento de datos V2 en esta etapa ni seguridad operacional.']
    (out/'informe.md').write_text('\n'.join(lines),encoding='utf-8'); (out/'manifiesto.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); print(comp.to_string(index=False)); print('Resultados:',out); return out

def register(out,uri):
    import mlflow
    out=Path(out); meta=json.loads((out/'manifiesto.json').read_text(encoding='utf-8')); summary=pd.read_csv(out/'resumen.csv'); comp=pd.read_csv(out/'comparacion_base_optimizado.csv')
    mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_V32_Optimizacion')
    for i,name in enumerate(FAMILIES):
        slug=['rf','gb','xgb'][i]; existing=mlflow.search_runs(filter_string=f"tags.benchmark_id = '{meta['id']}' AND tags.familia = '{slug}' AND attributes.status = 'FINISHED'")
        if not existing.empty: continue
        with mlflow.start_run(run_name=f'{slug}_{meta["id"]}'):
            mlflow.set_tags({'benchmark_id':meta['id'],'familia':slug,'protocolo':'Nested GroupKFold OOF; no test oficial; no promoción'})
            mlflow.log_params({'folds_externos':meta['folds_externos'],'folds_internos':meta['folds_internos'],'seed':SEED,'configuraciones':len(meta['grid'][name])})
            for _,r in summary[summary.modelo==name].iterrows():
                for k in ['rmse','mae','r2','nasa_score_por_fila','sobreestimacion_pct']: mlflow.log_metric(f'{r.variante}_{k}',float(r[k]))
            r=comp[comp.modelo==name].iloc[0]
            for k in ['delta_rmse','ic95_inf','ic95_sup','ic_bonf_inf','ic_bonf_sup']: mlflow.log_metric(k,float(r[k]))
            mlflow.log_artifacts(str(out),artifact_path='optimizacion_v32')
    print('Registro MLflow completado.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--run',type=Path); p.add_argument('--inner',type=int,default=3,choices=[2,3,4]); p.add_argument('--jobs',type=int,default=-1); p.add_argument('--bootstrap',type=int,default=10000); p.add_argument('--mlflow',action='store_true'); p.add_argument('--register-only',type=Path); p.add_argument('--uri',default='http://127.0.0.1:5000'); a=p.parse_args()
    if a.bootstrap<1000: p.error('--bootstrap debe ser >=1000')
    if not a.register_only and not a.run: p.error('Indica --run con la ejecución V3.1.')
    out=a.register_only or run(a.root,a.run,a.inner,a.jobs,a.bootstrap)
    if a.mlflow or a.register_only: register(out,a.uri)
