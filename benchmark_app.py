"""Interfaz Streamlit del benchmark. Ejecutar desde la raíz de RUL Lab."""
from pathlib import Path
import io, json, zipfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, confusion_matrix

BASE=Path(__file__).resolve().parent
COLORS=['#64748b','#0d9488','#d97706','#2563eb','#7c3aed']

def render_benchmark():
    st.title('RUL Lab | Evaluación y selección de modelos')
    st.caption('NASA C-MAPSS FD001 · Benchmark experimental · Modelos existentes V1/V2 intactos')
    st.info('La selección se realiza por menor RMSE de validación. El test oficial se muestra como evaluación posterior, no para elegir el ganador. ROC/AUC solo evalúa la tarea derivada de riesgo, no la regresión RUL.')
    root=BASE/'benchmark_resultados'; runs=sorted([p for p in root.glob('*') if (p/'manifiesto.json').is_file()],reverse=True)
    with st.expander('Ejecutar o actualizar benchmark',expanded=not runs):
        st.markdown('Utiliza la terminal local para entrenar los candidatos, guardar evidencias y evitar límites de ejecución en la nube.')
        st.code('python benchmark_fd001.py --repeats 3 --mlflow',language='bash')
        st.caption('Sin MLflow activo, omite --mlflow. Para un primer ensayo usa --repeats 1. El proceso no modifica los modelos originales.')
        if st.button('Actualizar resultados'): st.rerun()
    if not runs:
        st.warning('Aún no hay resultados del nuevo benchmark. Ejecuta el comando anterior. No se muestran curvas ficticias.')
        return
    run=st.selectbox('Ejecución',runs,format_func=lambda p:p.name)
    meta=json.loads((run/'manifiesto.json').read_text(encoding='utf-8'))
    df=pd.read_csv(run/'metricas.csv'); pred=pd.read_csv(run/'predicciones.csv'); lc=pd.read_csv(run/'curvas_aprendizaje.csv'); drift=pd.read_csv(run/'drift.csv')
    names=df.modelo.unique().tolist(); colors=dict(zip(names,COLORS)); winner=meta['ganador_validacion']; val=df[df.conjunto=='validacion'].sort_values('rmse'); best=val.iloc[0]
    a,b,c,d=st.columns(4); a.metric('Candidatos',len(names)); b.metric('Mejor en validación',winner); c.metric('RMSE validación',f'{best.rmse:.4f} ciclos'); d.metric('Motores train / val / test','80 / 20 / 100')
    tabs=st.tabs(['Comparación','Aprendizaje','Predicciones y residuos','ROC / riesgo','Robustez / drift','Evidencias'])
    with tabs[0]:
        split=st.radio('Conjunto de evaluación',['validacion','test_oficial','entrenamiento'],format_func=lambda x:{'validacion':'Validación (todos los ciclos)','test_oficial':'Test oficial (último ciclo)','entrenamiento':'Entrenamiento (datos originales)'}[x],horizontal=True)
        selected=df[df.conjunto==split].sort_values('rmse'); st.dataframe(selected[['modelo','rmse','mae','r2','nasa_score','nasa_score_por_fila','sobreestimaciones_gt30','segundos','n']],hide_index=True,use_container_width=True)
        metric=st.selectbox('Indicador para comparar',['rmse','mae','r2','nasa_score','sobreestimaciones_gt30','segundos'])
        fig,ax=plt.subplots(figsize=(8,3.6)); order=selected.sort_values(metric,ascending=metric!='r2'); ax.barh(order.modelo,order[metric],color=[colors[x] for x in order.modelo]); ax.invert_yaxis(); ax.set_xlabel(metric); ax.grid(axis='x',alpha=.18); fig.tight_layout(); show_fig(fig,'comparacion_'+metric)
        gap=val.iloc[1].rmse-best.rmse
        st.markdown(f'**Criterio de selección:** {winner} obtuvo el menor RMSE de validación. Diferencia con el segundo: **{gap:.4f} ciclos**. Una diferencia pequeña no demuestra superioridad estadística; se requiere validación adicional.')
        st.caption('NASA Score es una suma de penalizaciones; comparar solo dentro del mismo conjunto y tamaño. El tiempo depende del hardware. El aumento V2 utiliza más filas, no más motores.')
    with tabs[1]:
        st.markdown('Cada punto corresponde a un entrenamiento nuevo con 20, 40, 60 u 80 motores. La validación permanece fija y separada por motor.')
        choices=st.multiselect('Algoritmos',names,default=names,key='learning_models')
        fig,ax=plt.subplots(figsize=(9,4.8))
        for name in choices:
            q=lc[lc.modelo==name].groupby('motores').rmse_val.agg(['mean','std']).reset_index(); x=q.motores.to_numpy(float); y=q['mean'].to_numpy(float); sd=q['std'].fillna(0).to_numpy(float)
            ax.plot(x,y,marker='o',label=name,color=colors[name]); ax.fill_between(x,y-sd,y+sd,color=colors[name],alpha=.1)
        ax.set(xlabel='Motores de entrenamiento',ylabel='RMSE de validación (ciclos)',xticks=[20,40,60,80]); ax.grid(alpha=.2)
        if choices: ax.legend(fontsize=8)
        fig.tight_layout(); show_fig(fig,'curvas_aprendizaje_validacion')
        name=st.selectbox('Diagnóstico de sobreajuste',names,key='learning_model'); q=lc[lc.modelo==name].groupby('motores')[['rmse_train','rmse_val']].mean()
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(q.index,q.rmse_train,'o-',label='Entrenamiento'); ax.plot(q.index,q.rmse_val,'o-',label='Validación'); ax.set(xlabel='Motores',ylabel='RMSE (ciclos)',xticks=[20,40,60,80]); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); show_fig(fig,'curva_train_val')
        st.caption('La banda indica ±1 desviación estándar entre subconjuntos, no un intervalo de confianza. El punto de 80 motores usa el conjunto completo una vez. Random Forest no se entrena por épocas.')
    with tabs[2]:
        name=st.selectbox('Modelo',names,key='prediction_model'); split=st.radio('Datos',['test_oficial','validacion'],horizontal=True,key='prediction_split'); q=pred[(pred.modelo==name)&(pred.conjunto==split)]
        fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(q.rul_real,q.rul_predicho,alpha=.35,s=15,color=colors[name]); ax.plot([0,125],[0,125],'--',color='gray'); ax.set(xlabel='RUL real (ciclos)',ylabel='RUL predicho (ciclos)',xlim=(-3,128),ylim=(-3,128)); ax.grid(alpha=.15); fig.tight_layout(); show_fig(fig,'real_vs_predicho')
        fig,ax=plt.subplots(figsize=(8,3.6)); ax.hist(q.error,bins=30,color=colors[name],alpha=.8); ax.axvline(0,color='black',linestyle='--'); ax.set(xlabel='Predicho − real (ciclos)',ylabel='Frecuencia'); fig.tight_layout(); show_fig(fig,'residuos')
        st.caption('Error positivo: sobreestimación de la vida útil; error negativo: subestimación.')
        if split=='validacion':
            unit=st.selectbox('Motor de validación',sorted(q.unit.unique())); q=q[q.unit==unit].sort_values('cycle'); fig,ax=plt.subplots(figsize=(8,4)); ax.plot(q.cycle,q.rul_real,label='Real'); ax.plot(q.cycle,q.rul_predicho,label='Predicho'); ax.set(xlabel='Ciclo',ylabel='RUL'); ax.legend(); fig.tight_layout(); show_fig(fig,'rul_motor')
    with tabs[3]:
        st.warning('Análisis exploratorio de clasificación: riesgo si RUL real ≤ umbral. El puntaje continuo es −RUL predicho (mayor puntaje = mayor riesgo). No se utiliza ROC para escoger el regresor.')
        threshold=st.slider('Umbral experimental de riesgo (ciclos)',5,100,30,5); p=pred[pred.conjunto=='test_oficial']; summary=[]
        fig,axs=plt.subplots(1,2,figsize=(11,4.5)); axs[0].plot([0,1],[0,1],'--',color='gray',label='Azar')
        for name in names:
            q=p[p.modelo==name]; y=(q.rul_real<=threshold).astype(int); score=-q.rul_predicho
            if y.nunique()<2: continue
            fpr,tpr,_=roc_curve(y,score); precision,recall,_=precision_recall_curve(y,score); auc=roc_auc_score(y,score); ap=average_precision_score(y,score); tn,fp,fn,tp=confusion_matrix(y,q.rul_predicho<=threshold,labels=[0,1]).ravel()
            axs[0].plot(fpr,tpr,color=colors[name],label=f'{name} ({auc:.3f})'); axs[1].plot(recall,precision,color=colors[name],label=f'{name} ({ap:.3f})'); summary.append(dict(modelo=name,ROC_AUC=auc,AP=ap,VP=tp,FP=fp,FN=fn,VN=tn,sensibilidad=tp/(tp+fn),especificidad=tn/(tn+fp)))
        axs[0].set(xlabel='Falsos positivos',ylabel='Verdaderos positivos',title='ROC'); axs[1].set(xlabel='Recall',ylabel='Precisión',title='Precision–Recall');
        for ax in axs:
            ax.grid(alpha=.2)
            if summary: ax.legend(fontsize=7)
        fig.tight_layout(); show_fig(fig,f'roc_pr_umbral_{threshold}');
        if summary: st.dataframe(pd.DataFrame(summary),hide_index=True,use_container_width=True)
        else: st.warning('No hay ambas clases para este umbral; ROC/AUC no se puede calcular.')
        st.caption('El umbral define las etiquetas de riesgo. ROC recorre todos los cortes posibles del puntaje; la matriz de confusión usa el corte RUL predicho ≤ umbral. No es un límite aeronáutico certificado.')
    with tabs[4]:
        st.markdown('Perturbaciones sintéticas de un sensor, usando la desviación estándar del entrenamiento. Etiquetas RUL sin cambios. El KS compara el sensor del test original con el perturbado.')
        if drift.empty: st.info('No hay escenarios disponibles.')
        else:
            sensor=st.selectbox('Sensor',sorted(drift.sensor.unique())); metric=st.radio('Indicador',['rmse','delta_rmse_pct','nasa_score'],horizontal=True,key='drift_metric'); q=drift[drift.sensor==sensor]
            fig,ax=plt.subplots(figsize=(9,4.5))
            for name in names:
                z=q[q.modelo==name].sort_values('desviaciones'); ax.plot(z.desviaciones,z[metric],'o-',label=name,color=colors[name])
            ax.axvline(0,linestyle='--',color='gray'); ax.set(xlabel='Perturbación (desviaciones estándar)',ylabel=metric); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); show_fig(fig,'drift_'+sensor+'_'+metric)
            st.dataframe(q,hide_index=True,use_container_width=True)
            st.caption('KS no diagnostica fallas físicas. Este análisis es posterior a la selección y no prueba robustez en aeronaves reales.')
    with tabs[5]:
        st.json(meta,expanded=False)
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
            for f in run.rglob('*'):
                if f.is_file(): z.write(f,f.relative_to(run))
        st.download_button('Descargar evidencias (ZIP)',buffer.getvalue(),file_name=f'FD001_{run.name}.zip',mime='application/zip')
        st.code(f'python benchmark_fd001.py --register-only "{run.relative_to(BASE)}"',language='bash')
        st.caption('Registro separado en MLflow: RUL_Lab_FD001_Benchmark. No registra modelos como candidatos a producción ni cambia aliases.')

def show_fig(fig,name):
    st.pyplot(fig); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=180,bbox_inches='tight'); plt.close(fig); st.download_button('Descargar gráfico PNG',buf.getvalue(),file_name=name+'.png',mime='image/png',key='png_'+name)

if __name__=='__main__':
    st.set_page_config(page_title='RUL Lab | Model Benchmarking',page_icon='📊',layout='wide')
    render_benchmark()
