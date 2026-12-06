"""Dashboard científico: resultados leídos de los expedientes existentes."""
from pathlib import Path
import pandas as pd
import streamlit as st
from rul_v33_data import ROOT, REQUIRED, runs, load_expediente, load_benchmark
BASE = Path(__file__).resolve().parent

def metric_row(items):
    for c,(label,value,help_text) in zip(st.columns(len(items)),items):
        c.metric(label,value,help=help_text)

def render_dashboard():
    st.markdown('''<div style="background:linear-gradient(115deg,#0b1830,#174376);color:#fff;border-radius:18px;padding:28px 32px;margin-bottom:18px;border:1px solid #305b8f">
    <div style="color:#a8c9f4;font-size:12px;font-weight:700;letter-spacing:.16em">RUL LAB / INVESTIGACIÓN AEROESPACIAL / V3.3</div>
    <div style="font-size:32px;line-height:1.2;font-weight:800;margin:10px 0">Mantenimiento predictivo explicable</div>
    <div style="font-size:15px;color:#d2e4fb">NASA C-MAPSS FD001 · Predicción de vida útil · Evaluación de modelos · MLOps</div>
    </div>''',unsafe_allow_html=True)
    st.caption('Portada de investigación · Resultados documentados · Sin reentrenamiento')
    exp = runs(BASE,ROOT,REQUIRED)
    bm = runs(BASE,'benchmark_resultados',['manifiesto.json','metricas.csv'])
    left,right = st.columns(2)
    selected = left.selectbox('Expediente V3.2',exp,format_func=lambda p:p.name,key='v33_exp') if exp else None
    selected_b = right.selectbox('Benchmark V3.0 (fuente separada)',bm,format_func=lambda p:p.name,key='v33_bm') if bm else None
    if not exp: left.info('No se encontró expediente consolidado. Ejecuta el paso 7 de V3.2.')
    if not bm: right.info('No se encontró benchmark V3.0. El test oficial no se mostrará.')
    if selected:
        try:
            m,t,n = load_expediente(selected)
        except Exception as e:
            st.error(f'No se puede acreditar el expediente: {e}'); m=t=None
    else: m=t=None
    if t is not None:
        cv=t['cv']; multi=t['multisensor']; best=cv.loc[cv.rmse.idxmin()]; cost=cv.loc[cv.costo_multicriterio.idxmin()]; candidate=multi.loc[multi.rmse.idxmin()]; robust=multi.loc[multi.rmse_perturbado_max.idxmin()]
        st.subheader('01 / Validación científica · desarrollo FD001')
        metric_row([('Menor RMSE OOF',f'{best.rmse:.4f}',best.modelo),('Menor costo V3.1',f'{cost.costo_multicriterio:.2f}',cost.modelo),('Mejor RF multisensor',f'{candidate.rmse:.4f}',candidate.modelo),('Elegibles / bloqueados',f"{m['elegibles']} / {m['bloqueados']}",'Gobernanza experimental V3.2')])
        st.caption(f'Mejor RMSE V3.1: {best.modelo} · Mejor costo: {cost.modelo} · Mejor RMSE multisensor: {candidate.modelo}. Todos son resultados OOF, no test oficial.')
        st.warning('No hay promoción autorizada. Los resultados corresponden a una evaluación retrospectiva y no demuestran seguridad operacional.')
    st.subheader('02 / Test oficial histórico · 100 motores')
    if selected_b:
        try:
            b, q = load_benchmark(selected_b)
            v2 = q[q.modelo.eq('Random Forest + aumento V2')]
            if not v2.empty:
                r=v2.iloc[0]; metric_row([('RF aumento V2 · RMSE',f'{r.rmse:.4f}','Ciclos, último ciclo observado'),('NASA Score',f'{r.nasa_score:.2f}','Menor penalización es mejor'),('R²',f'{r.r2:.4f}','Coeficiente de determinación'),('Sobreestimaciones >30',str(int(r.sobreestimaciones_gt30)),'Conteo sobre 100 motores')])
            st.dataframe(q[['modelo','rmse','mae','r2','nasa_score','sobreestimaciones_gt30']],hide_index=True,use_container_width=True)
            st.caption(f"Fuente: {b['id']} · Test histórico, no criterio de selección de V3.2. No comparar NASA Score total con NASA Score por fila OOF.")
        except Exception as e: st.error(f'No se puede leer el benchmark: {e}')
    else: st.caption('Sin archivo fuente no se presentan cifras de test.')
    if t is None: return
    st.subheader('03 / Evidencias y decisión')
    a,b,c,d=st.tabs(['Selección y estadística','Optimización y robustez','Gobernanza','Trazabilidad'])
    with a:
        st.bar_chart(cv.sort_values('rmse').set_index('modelo')['rmse'])
        st.dataframe(cv[['modelo','rmse','mae','r2','costo_multicriterio']],hide_index=True,use_container_width=True)
        pair=t['pairs']; pair=pair[((pair.modelo_A=='Random Forest')&(pair.modelo_B=='XGBoost'))|((pair.modelo_A=='XGBoost')&(pair.modelo_B=='Random Forest'))]
        st.markdown('**Comparación pareada RF / XGBoost**'); st.dataframe(pair[['modelo_A','modelo_B','diferencia_A_menos_B','ic_bonf_inf','ic_bonf_sup','resultado_ajustado']],hide_index=True,use_container_width=True)
        st.caption('Intervalos sobre predicciones OOF fijas; no demuestran equivalencia ni capturan toda la incertidumbre del reentrenamiento.')
        st.markdown('**Sensibilidad de ponderaciones**'); st.bar_chart(t['sensitivity'].set_index('modelo')['cuota_fraccionaria_pct']); st.caption('Cuota de escenarios, no probabilidad de superioridad.')
    with b:
        st.dataframe(t['optimization'],hide_index=True,use_container_width=True)
        st.markdown(f'**Menor peor RMSE bajo drift individual:** {robust.modelo} ({robust.rmse_perturbado_max:.4f} ciclos).')
        st.dataframe(multi[['modelo','rmse','sobreestimacion_pct','rmse_perturbado_max','simultaneo_rmse_max','costo_multicriterio']],hide_index=True,use_container_width=True)
        p=t['pareto'].copy(); p['frontera']=p.frontera.map(lambda v:', '.join(v)); st.dataframe(p[['alcance','analisis','frontera']],hide_index=True,use_container_width=True)
    with c:
        st.dataframe(t['decisions'][['modelo','decision','criterios_cumplidos','motivos']],hide_index=True,use_container_width=True)
        st.markdown('**Siguiente requisito científico:** evaluación independiente con criterios fijados antes de observar los resultados, revisión humana y verificación del modelo final.')
    with d:
        st.caption(f'{n} entradas en el inventario. Las fuentes del dashboard se han cotejado con sus hashes; esto no equivale a verificar todo el ZIP.')
        st.dataframe(pd.DataFrame(m['origenes']),hide_index=True,use_container_width=True)
        if st.button('Verificar expediente completo SHA-256',key='v33_verify'):
            try:
                from consolidar_v32 import verify
                st.success(f'{verify(selected)} archivos verificados.')
            except Exception as e: st.error(str(e))
        st.caption('Abre Expediente científico para consultar el informe y descargar las evidencias. MLflow se verifica por separado.')
        st.code('python consolidar_v32.py --register-only "'+str(selected.relative_to(BASE))+'"',language='bash')
    st.caption('V3.3 · No se modifican V1/V2 · Pesos y reglas exploratorios · Perturbaciones artificiales · No certificación aeronáutica')
