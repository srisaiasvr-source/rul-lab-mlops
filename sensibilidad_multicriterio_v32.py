"""V3.2 paso 2: sensibilidad de ponderaciones sobre métricas OOF de V3.1."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, uuid
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
KEYS = ['rmse','nasa_score_por_fila','sobreestimacion_pct','drift_medio_positivo_pct']
LABELS = ['RMSE','NASA Score/fila','Sobreestimaciones >30','Degradación positiva']
DEFAULT = np.array([40,30,20,10])
EXPECTED = {'Regresión lineal','Random Forest','Gradient Boosting','XGBoost','Random Forest + aumento V2'}
TOL = 1e-9

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def costs(df):
    x = df[KEYS].to_numpy(float)
    if not np.isfinite(x).all() or (x<0).any(): raise ValueError('Métricas no válidas.')
    span = x.max(axis=0)-x.min(axis=0)
    return np.divide(x-x.min(axis=0),span,out=np.zeros_like(x),where=span>0)*100

def evaluate(df, weights):
    w=np.asarray(weights,float)
    if w.shape!=(4,) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0: raise ValueError('Pesos inválidos.')
    r=df[['modelo']+KEYS].copy(); r['costo']=costs(df)@(w/w.sum())
    r=r.sort_values(['costo','rmse','modelo']).reset_index(drop=True)
    r['empate_primer_lugar']=np.isclose(r.costo,r.costo.iloc[0],atol=TOL,rtol=0)
    return r

def grid_weights(step):
    if step not in (1,2,4,5,10,20,25,50,100): raise ValueError('El paso debe dividir 100.')
    n=100//step
    return np.array([(a,b,c,n-a-b-c) for a in range(n+1) for b in range(n-a+1) for c in range(n-a-b+1)],dtype=int)*step

def analyze(source, step=5):
    source=Path(source).resolve(); mp=source/'manifiesto.json'; rp=source/'ranking.csv'
    meta=json.loads(mp.read_text(encoding='utf-8-sig'))
    if meta.get('test_oficial_utilizado') is not False: raise ValueError('La fuente debe acreditar que no usó el test oficial.')
    df=pd.read_csv(rp)
    if not set(['modelo','costo_multicriterio']+KEYS).issubset(df) or set(df.modelo)!=EXPECTED or df.modelo.duplicated().any(): raise ValueError('Ranking V3.1 incompleto o inválido.')
    df=df.sort_values('modelo').reset_index(drop=True); c=costs(df); names=df.modelo.to_numpy()
    baseline=evaluate(df,DEFAULT); base_winners=baseline.loc[baseline.empate_primer_lugar,'modelo'].tolist()
    original=df.set_index('modelo').costo_multicriterio.reindex(baseline.modelo).to_numpy(float)
    if not np.allclose(original,baseline.costo,atol=1e-6,rtol=1e-8): raise ValueError('El ranking no reproduce la ponderación original V3.1.')
    w=grid_weights(step); scores=w@c.T/100
    mins=scores.min(axis=1); winners=np.isclose(scores,mins[:,None],atol=TOL,rtol=0); nwin=winners.sum(axis=1)
    ties=nwin>1; shares=(winners/nwin[:,None]).sum(axis=0); freq=pd.DataFrame({'modelo':names,'victorias_unicas':(winners & ~ties[:,None]).sum(axis=0),'primer_lugar_incluye_empates':winners.sum(axis=0),'cuota_fraccionaria_pct':shares/len(w)*100}).sort_values('cuota_fraccionaria_pct',ascending=False)
    sc=pd.DataFrame(w,columns=['peso_'+k for k in KEYS]); sc['ganadores']=[' | '.join(names[row]) for row in winners]; sc['empate']=ties; sc['costo_minimo']=mins; sc['margen_segundo']=np.sort(scores,axis=1)[:,1]-mins
    for i,name in enumerate(names): sc['costo_'+name]=scores[:,i]
    sc['traslado_pp_desde_base']=np.abs(w-DEFAULT).sum(axis=1)/2
    base_idx=np.flatnonzero(np.isin(names,base_winners)); changes=sc.loc[~winners[:,base_idx].any(axis=1)].sort_values(['traslado_pp_desde_base','margen_segundo'],ascending=[True,False]); near=changes.head(20)
    scenarios={'Original 40/30/20/10':DEFAULT,'Pesos iguales':[25,25,25,25],'Solo RMSE':[100,0,0,0],'Solo NASA Score':[0,100,0,0],'Solo sobreestimación':[0,0,100,0],'Solo drift':[0,0,0,100],'Prioridad precisión 50/30/10/10':[50,30,10,10]}
    rows=[]
    for label,ww in scenarios.items():
        rr=evaluate(df,ww); rows.append(dict(escenario=label,**{'peso_'+k:int(v) for k,v in zip(KEYS,ww)},ganadores=' | '.join(rr.loc[rr.empate_primer_lugar,'modelo']),costo_minimo=rr.costo.iloc[0],margen_segundo=rr.costo.iloc[1]-rr.costo.iloc[0]))
    cases=pd.DataFrame(rows)
    out=source.parent.parent/'benchmark_v32_paso2_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    for name,d in [('frecuencias',freq),('escenarios',sc),('escenarios_referencia',cases),('cambios_cercanos',near),('metricas_origen',df),('ranking_base',baseline)]: d.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4)); ax.barh(freq.modelo,freq.cuota_fraccionaria_pct,color='#2563eb'); ax.invert_yaxis(); ax.set_xlabel('Cuota de escenarios de ponderación (%)'); ax.set_xlim(0,100); ax.grid(axis='x',alpha=.2); fig.tight_layout(); fig.savefig(out/'frecuencia_ganadores.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.barh(baseline.modelo,baseline.costo,color='#0d9488'); ax.invert_yaxis(); ax.set_xlabel('Costo normalizado (pesos originales)'); ax.set_xlim(0,100); fig.tight_layout(); fig.savefig(out/'ranking_original.png',dpi=180); plt.close(fig)
    msg=f"Pesos originales: {', '.join(base_winners)}. Se evaluaron {len(w):,} combinaciones con paso {step} pp; {int(ties.sum())} empates. Mayor cuota de escenarios: {freq.iloc[0].modelo} ({freq.iloc[0].cuota_fraccionaria_pct:.2f}%)."
    change=(f"El cambio más cercano de ganador excluyendo al ganador base ocurre al trasladar {near.iloc[0].traslado_pp_desde_base:g} puntos porcentuales entre criterios (en esta cuadrícula), hacia {near.iloc[0].ganadores}." if len(near) else 'No se observó cambio de ganador en la cuadrícula.')
    report='# V3.2 — Paso 2: sensibilidad multicriterio\n\n'+msg+'\n\n'+change+'\n\n## Interpretación\n\nLos costos min-max se calculan entre los cinco candidatos y los pesos suman 100%. Los empates reparten una unidad de victoria entre sus ganadores. La cuota de escenarios describe una cuadrícula de pesos, no una probabilidad de superioridad ni una distribución de preferencias operacionales. La distancia es la mitad de la suma de diferencias absolutas de pesos. No se reentrena ni se consulta el test oficial. Los resultados dependen de las métricas OOF fijas, del conjunto de candidatos, del paso y de los criterios escogidos. No se ajustarán pesos para favorecer un modelo ni se promoverá un candidato automáticamente.\n'
    (out/'informe.md').write_text(report,encoding='utf-8')
    (out/'manifiesto.json').write_text(json.dumps(dict(fuente=str(source),fuente_id=meta.get('id'),sha256_ranking=digest(rp),sha256_manifiesto=digest(mp),sha256_codigo=digest(Path(__file__)),fecha_utc=datetime.now(timezone.utc).isoformat(),paso_pp=step,escenarios=len(w),empates=int(ties.sum()),pesos_base=DEFAULT.tolist(),ganadores_base=base_winners,test_oficial_utilizado=False),ensure_ascii=False,indent=2),encoding='utf-8')
    print(freq.to_string(index=False)); print('\n'+msg+'\n'+change); print('Resultados:',out); return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',required=True,type=Path); p.add_argument('--step',type=int,default=5); a=p.parse_args(); analyze(a.run,a.step)
