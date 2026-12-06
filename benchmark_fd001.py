"""Benchmark reproducible FD001. No modifica modelos/evidencias del proyecto existente."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, platform, time, sys, uuid
import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from xgboost import XGBRegressor
from scipy.stats import ks_2samp

BASE = Path(__file__).resolve().parent
COLS = ['unit','cycle'] + [f'op_setting_{i}' for i in range(1,4)] + [f'sensor_{i}' for i in range(1,22)]
SEED, CAP = 42, 125
NAMES = ['Regresión lineal','Random Forest','Gradient Boosting','XGBoost','Random Forest + aumento V2']
SLUGS = dict(zip(NAMES,['linear','rf','gb','xgb','rf_aug_v2']))
SENSORS = ['sensor_4','sensor_9','sensor_11','sensor_12','sensor_14']
SHIFTS = [-1,-.5,-.25,0,.25,.5,1]

def load_raw(path):
    df = pd.read_csv(path, sep=r'\s+', header=None)
    if df.shape[1] != 26 or df.empty: raise ValueError(f'{path}: se requieren 26 columnas y datos.')
    df.columns = COLS
    if not np.isfinite(df.to_numpy(float)).all() or df.duplicated(['unit','cycle']).any(): raise ValueError(f'{path}: datos inválidos o duplicados.')
    if (df[['unit','cycle']] < 1).any().any() or not (df[['unit','cycle']] % 1 == 0).all().all(): raise ValueError('IDs/ciclos inválidos.')
    return df

def get_features(root):
    p = root/'modelos'/'features_fd001_v1.pkl'
    if p.exists():
        features = list(joblib.load(p)) # solo archivo local de confianza del proyecto
        source = str(p)
    elif (root/'X_train_reference.csv').exists():
        features = list(pd.read_csv(root/'X_train_reference.csv',nrows=0).columns)
        source = 'X_train_reference.csv (cabeceras)'
    else: raise FileNotFoundError('Falta modelos/features_fd001_v1.pkl o X_train_reference.csv del proyecto.')
    if len(features)!=17 or len(set(features))!=17 or not set(features).issubset(set(COLS[2:])):
        raise ValueError(f'Se esperaban las 17 variables originales sin IDs ni ciclos: {features}')
    return features, source

def load_data(root):
    tr = load_raw(root/'train_FD001.txt'); te = load_raw(root/'test_FD001.txt')
    if sorted(tr.unit.unique()) != list(range(1,101)) or sorted(te.unit.unique()) != list(range(1,101)):
        raise ValueError('FD001 requiere IDs 1..100 en train y test.')
    if len(tr)!=20631 or len(te)!=13096: raise ValueError('FD001 esperado: 20631 filas train, 13096 test.')
    y = pd.read_csv(root/'RUL_FD001.txt',sep=r'\s+',header=None)
    if y.shape != (100,1) or not np.isfinite(y.to_numpy(float)).all() or (y[0]<0).any(): raise ValueError('RUL_FD001.txt inválido.')
    tr['rul_real'] = (tr.groupby('unit').cycle.transform('max')-tr.cycle).clip(upper=CAP)
    last = te.sort_values(['unit','cycle']).groupby('unit').tail(1).sort_values('unit').copy()
    last['rul_sin_recorte'] = y[0].to_numpy(); last['rul_real']=last.rul_sin_recorte.clip(upper=CAP)
    ids=np.random.default_rng(SEED).permutation(tr.unit.unique())
    return tr[tr.unit.isin(ids[:80])].copy(),tr[tr.unit.isin(ids[80:])].copy(),last,ids[:80],ids[80:]

def build(name, jobs):
    if name=='Regresión lineal': return LinearRegression()
    if name in (NAMES[1],NAMES[4]): return RandomForestRegressor(n_estimators=200,min_samples_leaf=2,random_state=SEED,n_jobs=jobs)
    if name==NAMES[2]: return GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=3,random_state=SEED)
    if name==NAMES[3]: return XGBRegressor(n_estimators=200,learning_rate=.05,max_depth=4,objective='reg:squarederror',random_state=SEED,n_jobs=jobs,tree_method='hist')
    raise ValueError(name)

def fit(name, data, features, jobs):
    model = build(name,jobs); t=time.perf_counter(); augmented=data
    if name==NAMES[4]:
        parts=[data]
        for sensor,sign in [('sensor_9',1),('sensor_11',-1)]:
            x=data.copy(); x[sensor]+=sign*data[sensor].std(); parts.append(x)
        augmented=pd.concat(parts,ignore_index=True)
    model.fit(augmented[features],augmented.rul_real)
    return model, time.perf_counter()-t

def predict(model,df,features):
    # Mismo posprocesamiento para todos. Nuevo protocolo, no modifica cifras históricas.
    p=np.asarray(model.predict(df[features]),float)
    if not np.isfinite(p).all(): raise ValueError('Predicciones no finitas')
    return p.clip(0,CAP)

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))

def metrics(y,p):
    e=np.asarray(p)-np.asarray(y)
    score=np.expm1(np.where(e<0,-e/13,e/10))
    return {'rmse':rmse(y,p),'mae':float(mean_absolute_error(y,p)),'r2':float(r2_score(y,p)), 'nasa_score':float(score.sum()),'nasa_score_por_fila':float(score.mean()),'sobreestimaciones_gt30':int((e>30).sum()),'n':len(e)}

def preds(df,p,name,split):
    return pd.DataFrame({'modelo':name,'conjunto':split,'unit':df.unit.to_numpy(),'cycle':df.cycle.to_numpy(),'rul_real':df.rul_real.to_numpy(),'rul_predicho':p,'error':p-df.rul_real.to_numpy()})

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def run(root=BASE,repeats=3,jobs=-1,progress=print):
    root=Path(root); features,source=get_features(root); tr,va,te,ids,vids=load_data(root)
    out=root/'benchmark_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    rows=[]; prediction=[]; learning=[]; drift=[]; parameters={}; fitted={}
    for i,name in enumerate(NAMES):
        progress(f'[{i+1}/{len(NAMES)}] {name}: entrenamiento completo y curvas')
        model,seconds=fit(name,tr,features,jobs); fitted[name]=model; parameters[name]={k:(str(v) if isinstance(v,float) and not np.isfinite(v) else v) for k,v in model.get_params().items()}
        for split,df in [('validacion',va),('entrenamiento',tr)]:
            p=predict(model,df,features); rows.append(dict(modelo=name,conjunto=split,segundos=seconds,**metrics(df.rul_real,p)))
            if split=='validacion': prediction.append(preds(df,p,name,split))
        full_train=next(x['rmse'] for x in rows if x['modelo']==name and x['conjunto']=='entrenamiento'); full_val=next(x['rmse'] for x in rows if x['modelo']==name and x['conjunto']=='validacion')
        learning.append(dict(modelo=name,motores=80,repeticion=0,rmse_train=full_train,rmse_val=full_val))
        for rep in range(repeats):
            subset_order=np.random.default_rng(SEED+rep+1).permutation(ids)
            for size in [20,40,60]:
                sub=tr[tr.unit.isin(subset_order[:size])]
                m,_=fit(name,sub,features,jobs)
                learning.append(dict(modelo=name,motores=size,repeticion=rep+1,rmse_train=rmse(sub.rul_real,predict(m,sub,features)),rmse_val=rmse(va.rul_real,predict(m,va,features))))
    # Selección antes de evaluar los datos oficiales de test.
    selected=min((r for r in rows if r['conjunto']=='validacion'),key=lambda x:(x['rmse'],x['mae'],x['modelo']))['modelo']
    progress(f'Selección por RMSE de validación: {selected}. Evaluando test oficial y drift.')
    for name,model in fitted.items():
        p=predict(model,te,features); base=rmse(te.rul_real,p)
        rows.append(dict(modelo=name,conjunto='test_oficial',segundos=next(r['segundos'] for r in rows if r['modelo']==name),**metrics(te.rul_real,p)))
        prediction.append(preds(te,p,name,'test_oficial'))
        for sensor in SENSORS:
            if sensor not in features: continue
            for shift in SHIFTS:
                modified=te.copy(); modified[sensor]+=shift*tr[sensor].std()
                pp=predict(model,modified,features); m=metrics(te.rul_real,pp)
                drift.append(dict(modelo=name,sensor=sensor,desviaciones=shift,ks_vs_test_original=float(ks_2samp(te[sensor],modified[sensor]).statistic),delta_rmse_pct=(m['rmse']/base-1)*100 if base else None,**m))
    pd.DataFrame(rows).to_csv(out/'metricas.csv',index=False)
    pd.concat(prediction,ignore_index=True).to_csv(out/'predicciones.csv',index=False)
    pd.DataFrame(learning).to_csv(out/'curvas_aprendizaje.csv',index=False)
    pd.DataFrame(drift).to_csv(out/'drift.csv',index=False)
    manifest={'id':out.name,'fecha_utc':datetime.now(timezone.utc).isoformat(),'protocolo':'Benchmark nuevo; RUL y predicciones limitados a 0..125; validación todos los ciclos; test último ciclo','seleccion':'Menor RMSE validación; desempate MAE','ganador_validacion':selected,'seed':SEED,'rul_max':CAP,'features':features,'fuente_features':source,'motores_train':ids.tolist(),'motores_val':vids.tolist(),'filas_train':len(tr),'filas_val':len(va),'filas_test':len(te),'repeticiones_curva':repeats,'parametros':parameters,'versiones':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'xgboost':xgboost.__version__},'sha256':{n:sha(root/n) for n in ['train_FD001.txt','test_FD001.txt','RUL_FD001.txt']},'codigo_sha256':sha(Path(__file__))}
    save_plots(out)
    (out/'manifiesto.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding='utf-8')
    progress(f'Benchmark completo: {out}'); return out

def save_plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    folder=out/'graficos'; folder.mkdir(exist_ok=True)
    scores=pd.read_csv(out/'metricas.csv'); lc=pd.read_csv(out/'curvas_aprendizaje.csv'); p=pd.read_csv(out/'predicciones.csv'); d=pd.read_csv(out/'drift.csv')
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
    v=scores[scores.conjunto=='validacion'].sort_values('rmse'); fig,ax=plt.subplots(figsize=(8,4)); ax.barh(v.modelo,v.rmse); ax.invert_yaxis(); ax.set_xlabel('RMSE validación (ciclos)'); save(fig,'01_comparacion_rmse')
    fig,ax=plt.subplots(figsize=(8,5))
    for name in NAMES:
        q=lc[lc.modelo==name].groupby('motores').rmse_val.mean(); ax.plot(q.index,q.values,'o-',label=name)
    ax.set(xlabel='Motores de entrenamiento',ylabel='RMSE validación (ciclos)'); ax.legend(fontsize=8); save(fig,'02_curvas_aprendizaje')
    for name in NAMES:
        q=lc[lc.modelo==name].groupby('motores')[['rmse_train','rmse_val']].mean(); fig,ax=plt.subplots(figsize=(7,4)); ax.plot(q.index,q.rmse_train,'o-',label='Train'); ax.plot(q.index,q.rmse_val,'o-',label='Validación'); ax.set(xlabel='Motores',ylabel='RMSE (ciclos)',title=name); ax.legend(); save(fig,'03_train_val_'+SLUGS[name])
        q=p[(p.modelo==name)&(p.conjunto=='test_oficial')]; fig,ax=plt.subplots(figsize=(5,5)); ax.scatter(q.rul_real,q.rul_predicho,alpha=.6); ax.plot([0,125],[0,125],'--'); ax.set(xlabel='RUL real',ylabel='RUL predicho',title=name); save(fig,'04_real_pred_'+SLUGS[name])
        fig,ax=plt.subplots(figsize=(7,4)); ax.hist(q.error,bins=20); ax.axvline(0,linestyle='--'); ax.set(xlabel='Error (predicho − real)',ylabel='Frecuencia',title=name); save(fig,'05_residuos_'+SLUGS[name])
    fig,ax=plt.subplots(figsize=(7,5)); ax.plot([0,1],[0,1],'--',color='gray')
    fig2,ax2=plt.subplots(figsize=(7,5)); any_roc=False
    for name in NAMES:
        q=p[(p.modelo==name)&(p.conjunto=='test_oficial')]; y=(q.rul_real<=30).astype(int)
        if y.nunique()!=2: continue
        any_roc=True; fpr,tpr,_=roc_curve(y,-q.rul_predicho); pr,re,_=precision_recall_curve(y,-q.rul_predicho); ax.plot(fpr,tpr,label=f'{name}: {roc_auc_score(y,-q.rul_predicho):.3f}'); ax2.plot(re,pr,label=f'{name}: {average_precision_score(y,-q.rul_predicho):.3f}')
    if any_roc:
        ax.set(xlabel='Falsos positivos',ylabel='Verdaderos positivos',title='ROC exploratoria: RUL ≤ 30'); ax.legend(fontsize=7); save(fig,'06_roc_umbral30'); ax2.set(xlabel='Recall',ylabel='Precisión',title='PR exploratoria: RUL ≤ 30'); ax2.legend(fontsize=7); save(fig2,'07_precision_recall_umbral30')
    else: plt.close(fig); plt.close(fig2)
    if not d.empty:
        for sensor in d.sensor.unique():
            fig,ax=plt.subplots(figsize=(8,4))
            for name in NAMES:
                q=d[(d.sensor==sensor)&(d.modelo==name)].sort_values('desviaciones'); ax.plot(q.desviaciones,q.rmse,'o-',label=name)
            ax.set(xlabel='Desviaciones estándar',ylabel='RMSE (ciclos)',title=sensor); ax.legend(fontsize=7); save(fig,'08_drift_'+sensor)

def register_mlflow(out,uri='http://127.0.0.1:5000'):
    import mlflow
    out=Path(out); meta=json.loads((out/'manifiesto.json').read_text(encoding='utf-8')); df=pd.read_csv(out/'metricas.csv')
    mlflow.set_tracking_uri(uri); mlflow.set_experiment('RUL_Lab_FD001_Benchmark')
    # Evita duplicar un registro que ya finalizó correctamente.
    for name in NAMES:
        existing=mlflow.search_runs(filter_string=f"tags.benchmark_id = '{meta['id']}' AND tags.modelo_slug = '{SLUGS[name]}' AND attributes.status = 'FINISHED'")
        if not existing.empty: continue
        with mlflow.start_run(run_name=SLUGS[name]+'_'+meta['id']):
            mlflow.set_tags({'benchmark_id':meta['id'],'modelo_slug':SLUGS[name],'modelo':name,'seleccion_validacion':str(name==meta['ganador_validacion']),'protocolo':meta['protocolo']})
            mlflow.log_params({'seed':SEED,'rul_max':CAP,'n_features':len(meta['features']),'aumento_v2':str(name==NAMES[4]),**{f'model_{k}':str(v)[:500] for k,v in meta['parametros'][name].items()}})
            for _,r in df[df.modelo==name].iterrows():
                for k in ['rmse','mae','r2','nasa_score','nasa_score_por_fila','sobreestimaciones_gt30','segundos']:
                    mlflow.log_metric(f'{r.conjunto}_{k}',float(r[k]))
            mlflow.log_artifacts(str(out),artifact_path='benchmark')
    print('Registro MLflow finalizado (experimento separado).')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=BASE); parser.add_argument('--repeats',type=int,default=3,choices=[1,2,3,5]); parser.add_argument('--jobs',type=int,default=-1); parser.add_argument('--mlflow',action='store_true'); parser.add_argument('--register-only',type=Path); parser.add_argument('--uri',default='http://127.0.0.1:5000'); args=parser.parse_args()
    result=args.register_only or run(args.root,args.repeats,args.jobs)
    if args.mlflow or args.register_only: register_mlflow(result,args.uri)
