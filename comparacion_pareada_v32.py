"""V3.2 paso 1: análisis pareado de predicciones OOF fijas de V3.1."""
from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import argparse, hashlib, json, uuid
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
EXPECTED=['Regresión lineal','Random Forest','Gradient Boosting','XGBoost','Random Forest + aumento V2']

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare(source, B=10000, seed=42):
    source=Path(source).resolve()
    manifest=source/'manifiesto.json'; csv=source/'predicciones_oof.csv'
    meta=json.loads(manifest.read_text(encoding='utf-8-sig'))
    if meta.get('test_oficial_utilizado') is not False: raise ValueError('El manifiesto no acredita ausencia de test oficial.')
    p=pd.read_csv(csv)
    required={'modelo','conjunto','unit','cycle','rul_real','rul_predicho','error','fold'}
    if not required.issubset(p): raise ValueError('CSV OOF incompleto.')
    if set(p.modelo)!=set(EXPECTED) or set(p.conjunto)!={'oof'}: raise ValueError('Candidatos o conjunto inesperados.')
    if p.duplicated(['modelo','unit','cycle']).any(): raise ValueError('Predicciones duplicadas.')
    if not np.isfinite(p[['unit','cycle','rul_real','rul_predicho','error','fold']].to_numpy(float)).all(): raise ValueError('Valores inválidos.')
    if not np.allclose(p.error,p.rul_predicho-p.rul_real,rtol=1e-9,atol=1e-9): raise ValueError('Errores inconsistentes.')
    ref=p[p.modelo==EXPECTED[0]].set_index(['unit','cycle']).sort_index()
    if ref.groupby(level=0).fold.nunique().max()!=1 or len(ref)!=meta['filas'] or ref.index.get_level_values(0).nunique()!=meta['motores']: raise ValueError('Cobertura OOF incorrecta.')
    declared={int(u):int(f['fold']) for f in meta['particiones'] for u in f['motores_val']}
    if any(set(f['motores_train']) & set(f['motores_val']) for f in meta['particiones']): raise ValueError('Solapamiento train/validación declarado.')
    if len(declared)!=meta['motores'] or sum(len(f['motores_val']) for f in meta['particiones'])!=meta['motores'] or any(declared[int(u)]!=int(f) for u,f in zip(ref.index.get_level_values(0),ref.fold)): raise ValueError('Particiones inconsistentes.')
    counts=ref.groupby(level=0).size(); rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),size=B)
    n=weights@counts.to_numpy(); draws={}; points={}
    for name in EXPECTED:
        q=p[p.modelo==name].set_index(['unit','cycle']).sort_index()
        if not q.index.equals(ref.index) or not np.allclose(q.rul_real,ref.rul_real) or not np.array_equal(q.fold,ref.fold): raise ValueError('Modelos no alineados.')
        sq=q.error.pow(2).groupby(level=0).sum().reindex(counts.index).to_numpy()
        draws[name]=np.sqrt((weights@sq)/n); points[name]=np.sqrt(sq.sum()/counts.sum())
    pairs=list(combinations(EXPECTED,2)); rows=[]
    for a,b in pairs:
        d=draws[a]-draws[b]; lo,hi=np.quantile(d,[.025,.975]); blo,bhi=np.quantile(d,[.05/(2*len(pairs)),1-.05/(2*len(pairs))]);
        rows.append(dict(modelo_A=a,modelo_B=b,rmse_A=points[a],rmse_B=points[b],diferencia_A_menos_B=points[a]-points[b],ic95_inf=lo,ic95_sup=hi,ic_bonf_inf=blo,ic_bonf_sup=bhi,excluye_cero_95=bool(lo>0 or hi<0),excluye_cero_bonf=bool(blo>0 or bhi<0),resultado_ajustado=(b if blo>0 else a if bhi<0 else 'No concluyente')))
    df=pd.DataFrame(rows); out=source.parent.parent/'benchmark_v32_paso1_resultados'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); out.mkdir(parents=True)
    df.to_csv(out/'comparaciones.csv',index=False,encoding='utf-8-sig')
    (out/'manifiesto.json').write_text(json.dumps(dict(fuente=str(source),fuente_id=meta['id'],sha256_oof=digest(csv),sha256_manifiesto=digest(manifest),sha256_codigo=digest(Path(__file__)),fecha_utc=datetime.now(timezone.utc).isoformat(),bootstrap=B,seed=seed,motores=len(counts),filas_por_modelo=len(ref),comparaciones=len(pairs),test_oficial_utilizado=False),indent=2,ensure_ascii=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6)); y=np.arange(len(df)); ax.hlines(y,df.ic_bonf_inf,df.ic_bonf_sup,color='#94a3b8',lw=2,label='IC 99.5% individual (Bonferroni)'); ax.hlines(y,df.ic95_inf,df.ic95_sup,color='#2563eb',lw=4,label='IC 95% individual'); ax.scatter(df.diferencia_A_menos_B,y,color='#111827',zorder=3); ax.axvline(0,color='gray',ls='--'); ax.set_yticks(y,[a+' − '+b for a,b in zip(df.modelo_A,df.modelo_B)]); ax.invert_yaxis(); ax.set_xlabel('Diferencia de RMSE A − B (ciclos)'); ax.legend(loc='best'); fig.tight_layout(); fig.savefig(out/'intervalos_pareados.png',dpi=180); plt.close(fig)
    q=df[(df.modelo_A=='Random Forest') & (df.modelo_B=='XGBoost')].iloc[0]
    msg=f"RF − XGBoost = {q.diferencia_A_menos_B:.4f} ciclos; IC95% [{q.ic95_inf:.4f}, {q.ic95_sup:.4f}]; IC99.5% [{q.ic_bonf_inf:.4f}, {q.ic_bonf_sup:.4f}]. Resultado ajustado: {q.resultado_ajustado}."
    (out/'informe.md').write_text('# V3.2 — Paso 1: comparación pareada\n\n'+msg+'\n\nDiez pares, bootstrap de motores completos sobre predicciones OOF fijas. RMSE ponderado por filas. IC percentiles individuales; Bonferroni usa alfa 0.05/10 para cada par como ajuste conservador aproximado. No incluye toda la incertidumbre del reentrenamiento. Si el intervalo incluye cero, no se demuestra superioridad ni equivalencia. Análisis retrospectivo complementario de FD001, no validación independiente. No se modifican modelos ni resultados de origen.\n',encoding='utf-8')
    print(df[['modelo_A','modelo_B','diferencia_A_menos_B','ic95_inf','ic95_sup','resultado_ajustado']].to_string(index=False)); print('\n'+msg); print('Resultados:',out); return out

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--run',type=Path,required=True,help='Carpeta exacta de resultados V3.1'); a.add_argument('--bootstrap',type=int,default=10000); args=a.parse_args()
    if args.bootstrap<2000: a.error('Use al menos 2000 remuestras; se recomiendan 10000.')
    compare(args.run,args.bootstrap)
