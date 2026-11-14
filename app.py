"""Panel local de tesis: RUL turbofán + SHAP + drift simulado.

Solo debe cargar modelos pickle que el propio usuario generó o verificó.
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


from rul_utils import (MODEL_FILES, attach_official_rul, drift_stats, last_cycle_rows,
                       load_cmapps, load_features, metrics, nasa_score,
                       predict_df, shifted_sensor)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "modelos"
MODEL_DIR.mkdir(exist_ok=True)
st.set_page_config(page_title="RUL Lab | Turbinas", page_icon="✈️", layout="wide")
st.markdown("""
<style>
    .block-container{padding-top:1.8rem;max-width:1380px}
    h1,h2,h3{letter-spacing:-0.025em}
    [data-testid="stMetric"] {background:#eef3fc;border-radius:12px;padding:12px}
    .smallnote{font-size:.9rem;color:#687386}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_model(version, mod_ts, features_ts):

    if version == "V1":
        archivo_modelo = "modelo_rul_fd001_v1.pkl"
        archivo_features = "features_fd001_v1.pkl"
    else:
        archivo_modelo = "modelo_rul_fd001_v2.pkl"
        archivo_features = "features_fd001_v2.pkl"

    if version == "V2":
        from descargar_modelo import asegurar_modelo_v2
        asegurar_modelo_v2()

    model = joblib.load(MODEL_DIR / archivo_modelo)

    features = load_features(
        joblib.load(MODEL_DIR / archivo_features)
    )

    return model, features


def loaded_assets():
    paths = [MODEL_DIR / n for n in MODEL_FILES]
    if not all(p.is_file() for p in paths):
        return None, None
    stamps = [p.stat().st_mtime_ns for p in paths]
    return get_model(*stamps)


def read_upload(upload, name):
    if upload is None:
        return None
    try:
        upload.seek(0)
        return load_cmapps(upload)
    except Exception as exc:
        st.error(f"No se pudo leer {name}: {exc}")
        return None


def number_card(col, label, val, help_text=None):
    col.metric(label, val, help=help_text)

st.title("✈️ RUL Lab — Turbinas aeroespaciales")
st.caption("Prototipo local de investigación | NASA C-MAPSS FD001 · Predicción · XAI · Drift")

with st.sidebar:
    st.header("Panel de investigación")

    version_modelo = st.selectbox(
        "Versión del modelo RUL",
        ["V1", "V2"],
        index=0,
        key="version_modelo"
    )

    page = st.radio(
        "Ir a",
        ["Resumen", "Predicción RUL", "Explicabilidad SHAP", "Drift controlado", "Motor turbofán interactivo V4"],
        index=0
    )

    if page == "Motor turbofán interactivo V4":
        st.switch_page("pages/07_Turbofan_Interactivo.py")

    st.divider()
    st.subheader("Archivos de evaluación")
    test_file = st.file_uploader("test_FD001.txt", type=["txt", "csv"], key="test")
    rul_file = st.file_uploader("RUL_FD001.txt (opcional)", type=["txt"], key="rul")
    ref_file = st.file_uploader("X_train_reference.csv (para drift)", type=["csv"], key="ref")
    st.caption("Los archivos se procesan localmente. El modelo no se envía a un servidor externo.")

model, features = None, None

try:
    if version_modelo == "V1":
        archivo_modelo = "modelo_rul_fd001_v1.pkl"
        archivo_features = "features_fd001_v1.pkl"
    else:
        archivo_modelo = "modelo_rul_fd001_v2.pkl"
        archivo_features = "features_fd001_v2.pkl"

    if version_modelo == "V2":
        from descargar_modelo import asegurar_modelo_v2
        asegurar_modelo_v2()

    ruta_modelo = MODEL_DIR / archivo_modelo
    ruta_features = MODEL_DIR / archivo_features

    model, features = get_model(
        version_modelo,
        ruta_modelo.stat().st_mtime_ns,
        ruta_features.stat().st_mtime_ns
    )

except Exception as exc:
    st.error(
        f"No fue posible cargar el modelo {version_modelo}. "
        f"Detalle: {exc}"
    )
if model is None:
    st.info("Modo demostración: copia `modelo_rul_fd001_v1.pkl` y `features_fd001_v1.pkl` de tu Colab a la carpeta **modelos/** y reinicia o recarga la página. No cargues archivos .pkl de origen desconocido.")
else:
    st.success(f"Modelo local cargado · {len(features)} variables · {type(model).__name__}")

test = read_upload(test_file, "test_FD001.txt")
if test is not None and model is not None:
    try:
        test = predict_df(model, features, test)
        if rul_file is not None:
            rul_file.seek(0)
            test = attach_official_rul(test, rul_file)
    except Exception as exc:
        st.error(f"Error de predicción o etiquetas RUL: {exc}")
        test = None

if page == "Resumen":
    a, b, c, d = st.columns(4)
    number_card(a, "Motores baseline", "100")
    number_card(b, "Variables", "17")
    number_card(c, "Champion preliminar", "Random Forest")
    number_card(d, "RMSE validación", "18.4331")
    st.caption("Estas son métricas históricas del experimento de Google Colab: 80 motores de entrenamiento, 20 de validación. No son resultados de la sesión actual.")
    st.subheader("Comparación registrada en Baseline V1")
    results = pd.DataFrame([
        ["Random Forest", 18.433141, 13.581709, 0.804508],
        ["Gradient Boosting", 18.463949, 13.867020, 0.803854],
        ["XGBoost", 18.569066, 13.620727, 0.801615],
        ["Regresión lineal", 21.363120, 17.438987, 0.737422]],
        columns=["Modelo", "RMSE", "MAE", "R²"])
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.subheader("Caso documentado: motor 50, ciclo 168")
    a,b,c=st.columns(3)
    a.metric("RUL real", "30 ciclos")
    b.metric("RUL predicho", "31.7011 ciclos")
    c.metric("Error absoluto", "1.7011 ciclos")
    st.write("**Próximo objetivo:** evaluar el conjunto oficial `test_FD001.txt` y explicar el efecto de perturbaciones controladas de sensores. Para la evaluación oficial, el RUL de prueba debe provenir de `RUL_FD001.txt`.")
    st.warning("La web es un prototipo académico: no es un sistema certificado para decisiones de mantenimiento aeronáutico.")

elif page == "Predicción RUL":
    st.header("Predicción por motor")
    if test is None:
        st.info("Necesitas el modelo en `modelos/` y el archivo `test_FD001.txt` en el panel izquierdo para generar predicciones nuevas.")
    else:
        ids = sorted(test.engine_id.unique().tolist())
        selected = st.selectbox("Selecciona un motor", ids)
        motor = test.loc[test.engine_id == selected]
        last = motor.iloc[-1]
        c1,c2,c3 = st.columns(3)
        c1.metric("Motor", int(selected))
        c2.metric("Ciclo más reciente", int(last.cycle))
        c3.metric("RUL estimado", f"{last.RUL_predicho:.2f} ciclos")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(motor.cycle, motor.RUL_predicho, label="RUL estimado", linewidth=2)
        if "RUL_real" in motor:
            ax.plot(motor.cycle, motor.RUL_real, label="RUL real (recortado a 125)", linestyle="--")
        ax.set(xlabel="Ciclo", ylabel="RUL (ciclos)")
        ax.legend(); ax.grid(alpha=.25)
        st.pyplot(fig, clear_figure=True)
        if "RUL_real" in test:
            final = last_cycle_rows(test)
            vals = metrics(final.RUL_real, final.RUL_predicho)
            st.subheader("Evaluación de prueba — último ciclo de cada motor")
            c1, c2, c3, c4=st.columns(4)
            c1.metric("RMSE", f"{vals['RMSE']:.3f}")
            c2.metric("MAE", f"{vals['MAE']:.3f}")
            c3.metric("R²", f"{vals['R2']:.3f}")
            c4.metric("NASA Score", f"{nasa_score(final.RUL_real, final.RUL_predicho):.1f}")
            st.caption("Evaluación sobre 100 motores en su último ciclo registrado; RUL real recortado a 125, consistente con Baseline V1. No comparar directamente con métricas por ciclo de validación.")
            st.download_button("Descargar predicciones por motor (CSV)", data=final.to_csv(index=False).encode("utf-8-sig"), file_name="predicciones_fd001_test_ultimo_ciclo.csv", mime="text/csv")
        else:
            st.info("Añade `RUL_FD001.txt` para calcular métricas contra valores reales de prueba.")

elif page == "Explicabilidad SHAP":
    st.header("Explicación SHAP de una predicción")
    if test is None:
        st.info("Para obtener una explicación nueva, carga el modelo y `test_FD001.txt`.")
    else:
        engine = st.selectbox("Motor a explicar", sorted(test.engine_id.unique().tolist()), key="shap_engine")
        motor = test[test.engine_id == engine]
        row_idx = st.selectbox("Ciclo", list(motor.index), format_func=lambda i: str(int(test.loc[i, 'cycle'])))
        sample = test.loc[[row_idx], features]
        st.metric("RUL predicho", f"{float(test.loc[row_idx, 'RUL_predicho']):.2f} ciclos")
        if st.button("Calcular explicación SHAP", type="primary"):
            try:
                import shap
                explainer = shap.TreeExplainer(model)
                explanation = explainer(sample)[0]
                import matplotlib.pyplot as plt
                plt.close("all")
                shap.plots.waterfall(explanation, max_display=12, show=False)
                st.pyplot(plt.gcf(), clear_figure=True)
                local = pd.DataFrame({"Variable": features, "SHAP": explanation.values})
                local["|SHAP|"] = local["SHAP"].abs()
                st.dataframe(local.sort_values("|SHAP|", ascending=False).head(12), use_container_width=True, hide_index=True)
                st.caption(f"Comprobación de aditividad: valor base + suma SHAP = {float(explanation.base_values + explanation.values.sum()):.4f}")
            except Exception as exc:
                st.error(f"No se pudo calcular SHAP: {exc}")
                st.caption("Usa el modelo Random Forest entrenado por ti. TreeExplainer no soporta todos los tipos de estimadores.")

else:
    st.header("Drift controlado — simulación de un cambio de sensor")
    st.write("Se modifica artificialmente un sensor de prueba para medir **Data Drift** y el impacto sobre RUL. Esta simulación no demuestra por sí sola **Concept Drift**.")
    if test is None or model is None or ref_file is None:
        st.info("Carga el modelo, `test_FD001.txt` y `X_train_reference.csv` desde Colab. RUL_FD001.txt es opcional, pero necesario para evaluar RMSE antes y después.")
    else:
        try:
            ref_file.seek(0)
            reference = pd.read_csv(ref_file)
            available = [f for f in features if f in reference.columns]
            if not available:
                st.error("X_train_reference.csv no contiene las variables esperadas por el modelo.")
            else:
                sensor = st.selectbox("Sensor al que aplicar cambio", available, index=available.index("sensor_9") if "sensor_9" in available else 0)
                severity = st.slider("Intensidad del sesgo (desviaciones estándar)", -2.0, 2.0, 0.5, 0.05)
                changed, offset = shifted_sensor(test, sensor, severity, reference)
                changed = predict_df(model, features, changed)
                before = drift_stats(reference[sensor], test[sensor])
                after = drift_stats(reference[sensor], changed[sensor])
                st.subheader("Monitoreo y alertas de Data Drift")
                ks_actual = float(after["KS"])
                ks_original = float(before["KS"])

                umbral_ks = 0.30
                umbral_rmse = 20.0

                degradacion_rmse = None

                if "RUL_real" in test.columns:
                    normal_final_alerta = last_cycle_rows(test)
                    changed_final_alerta = last_cycle_rows(changed)

                    rmse_original_alerta = metrics(
                        normal_final_alerta.RUL_real,
                        normal_final_alerta.RUL_predicho
                    )["RMSE"]

                    rmse_modificado_alerta = metrics(
                        changed_final_alerta.RUL_real,
                        changed_final_alerta.RUL_predicho
                    )["RMSE"]

                    if rmse_original_alerta > 0:
                        degradacion_rmse = (
                            (rmse_modificado_alerta - rmse_original_alerta)
                            / rmse_original_alerta
                        ) * 100

                if (
                    ks_actual >= umbral_ks
                    and degradacion_rmse is not None
                    and degradacion_rmse >= umbral_rmse
                ):
                    estado = "CRÍTICO"
                    st.error(
                        "ALERTA CRÍTICA: Drift estadístico acompañado "
                        "de degradación importante del RMSE."
                    )

                elif ks_actual >= umbral_ks:
                    estado = "ADVERTENCIA"
                    st.warning(
                        "ADVERTENCIA: Se supera el umbral experimental "
                        "de KS. Revisar el comportamiento del sensor."
                    )

                else:
                    estado = "NORMAL"
                    st.success(
                        "NORMAL: KS por debajo del umbral experimental."
                    )

                a1, a2, a3 = st.columns(3)

                a1.metric("Estado", estado)
                a2.metric("KS actual", f"{ks_actual:.3f}")

                a3.metric(
                    "Variación RMSE",
                    f"{degradacion_rmse:+.2f}%"
                    if degradacion_rmse is not None
                    else "No disponible"
                )

                st.caption(
                    "Umbrales exploratorios: KS >= 0.30 y "
                    "degradación RMSE >= 20%. "
                    "Requieren calibración antes de uso operativo."
                )
                st.subheader("Registro de experimentos")

                if st.button(
                    "Guardar experimento",
                    key="guardar_experimento_drift"
                ):
                    try:
                        archivo = Path(__file__).resolve().parent / "experimentos_drift.csv"

                        registro = pd.DataFrame([{
                            "fecha": datetime.now().isoformat(timespec="seconds"),
                            "dataset": "NASA C-MAPSS FD001",
                            "version_modelo": version_modelo,
                            "sensor": sensor,
                            "intensidad": severity,
                            "ks_original": ks_original,
                            "ks_perturbado": ks_actual,
                            "wasserstein_original": before["Wasserstein"],
                            "wasserstein_perturbado": after["Wasserstein"],
                            "rmse_original": (
                                rmse_original_alerta
                                if degradacion_rmse is not None else None
                            ),
                            "rmse_perturbado": (
                                rmse_modificado_alerta
                                if degradacion_rmse is not None else None
                            ),
                            "variacion_rmse_pct": degradacion_rmse,
                            "estado": estado
                        }])

                        registro.to_csv(
                            archivo,
                            mode="a",
                            header=not archivo.exists(),
                            index=False,
                            encoding="utf-8-sig"
                        )

                        st.success("Experimento guardado correctamente.")

                    except Exception as e:
                        st.error(f"No se pudo guardar el experimento: {e}")
                a,b,c=st.columns(3)
                a.metric("Sesgo artificial aplicado", f"{offset:.4f}")
                b.metric("KS antes / después", f"{before['KS']:.3f} / {after['KS']:.3f}")
                c.metric("Wasserstein antes / después", f"{before['Wasserstein']:.3f} / {after['Wasserstein']:.3f}")
                graph = pd.DataFrame({"Referencia entrenamiento": reference[sensor].describe(), "Test original": test[sensor].describe(), "Test con perturbación": changed[sensor].describe()})
                st.dataframe(graph, use_container_width=True)
                if "RUL_real" in test:
                    normal_final = last_cycle_rows(test)
                    changed_final = last_cycle_rows(changed)
                    orig_metric = metrics(normal_final.RUL_real, normal_final.RUL_predicho)
                    changed_metric = metrics(changed_final.RUL_real, changed_final.RUL_predicho)
                    col1,col2=st.columns(2)
                    col1.metric("RMSE original, test", f"{orig_metric['RMSE']:.3f}")
                    col2.metric("RMSE con cambio artificial", f"{changed_metric['RMSE']:.3f}", delta=f"{changed_metric['RMSE'] - orig_metric['RMSE']:+.3f}", delta_color="inverse")
                    st.caption("Los valores RUL reales se mantienen fijos; solo se perturba una señal. Esta prueba es una simulación de cambio en medición, no una comprobación de Concept Drift real.")
                else:
                    st.info("Para medir degradación de RMSE, agrega también `RUL_FD001.txt`.")
        except Exception as exc:
            st.error(f"No se pudo ejecutar la simulación: {exc}")
if (
    "test" in locals()
    and "model" in locals()
    and "ref_file" in locals()
    and "sensor" in locals()
    and "severity" in locals()
    and "features" in locals()
    and "changed" in locals()
    and test is not None
    and model is not None
    and ref_file is not None
    and changed is not None
):
        st.subheader("Explicabilidad SHAP bajo Data Drift")
        motor_shap = st.selectbox(
            "Selecciona un motor para comparar",
            sorted(test["engine_id"].unique().tolist()),    
            key="motor_drift_shap"
        )

        if st.button(
            "Comparar SHAP antes y después",
            key="comparar_drift_shap"
        ):
            try:
                import shap

                # Reconstruir la perturbación actual
                ref_file.seek(0)
                referencia_shap = pd.read_csv(ref_file)

                datos_modificados = changed.copy()

                # Seleccionar último ciclo del motor
                motor_datos = test[
                    test["engine_id"] == motor_shap
                ].sort_values("cycle")

                idx = motor_datos.index[-1]

                X_original = test.loc[[idx], features]
                X_modificado = datos_modificados.loc[[idx], features]

                # Calcular SHAP
                explainer = shap.TreeExplainer(model)

                shap_original = explainer(X_original)[0]
                shap_modificado = explainer(X_modificado)[0]

                comparacion = pd.DataFrame({
                    "Sensor": features,
                    "SHAP original": shap_original.values,
                    "SHAP perturbado": shap_modificado.values
                })

                comparacion["Cambio SHAP"] = (
                    comparacion["SHAP perturbado"]
                    - comparacion["SHAP original"]
                )

                comparacion = comparacion.sort_values(
                    "Cambio SHAP",
                    key=abs,
                    ascending=False
                )

                # Comparar predicciones
                pred_original = float(
                    model.predict(X_original)[0]
                )

                pred_modificada = float(
                    model.predict(X_modificado)[0]
                )

                # Validación matemática de SHAP
                diferencia_rul = pred_modificada - pred_original

                diferencia_shap = float(
                    shap_modificado.values.sum()
                    - shap_original.values.sum()
                )

                error_reconstruccion = abs(
                    diferencia_rul - diferencia_shap
                )

                st.subheader("Validación matemática de SHAP")

                v1, v2, v3 = st.columns(3)

                v1.metric(
                    "Diferencia RUL",
                    f"{diferencia_rul:.4f}"
                )

                v2.metric(
                    "Suma diferencias SHAP",
                    f"{diferencia_shap:.4f}"
                )

                v3.metric(
                    "Error de reconstrucción",
                    f"{error_reconstruccion:.8f}"
                )

                if error_reconstruccion < 0.0001:
                    st.success(
                        "Validación correcta: SHAP reconstruye el cambio de predicción."
                    )
                else:
                    st.warning(
                        "La reconstrucción SHAP presenta diferencias. Revisar los cálculos."
                    )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "RUL original",
                    f"{pred_original:.2f}"
                )

                c2.metric(
                    "RUL perturbado",
                    f"{pred_modificada:.2f}"
                )

                c3.metric(
                    "Cambio de RUL",
                    f"{pred_modificada - pred_original:+.2f}"
                )

                st.dataframe(
                    comparacion,
                    use_container_width=True
                )

                st.bar_chart(
                    comparacion.set_index("Sensor")[
                        ["SHAP original", "SHAP perturbado"]
                    ]
                )

                st.download_button(
                    "Descargar comparación SHAP",
                    comparacion.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name=f"SHAP_Drift_Motor{motor_shap}.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Error al calcular SHAP: {e}")
st.divider()
st.header("Historial de experimentos Data Drift")

archivo_historial = (
    Path(__file__).resolve().parent
    / "experimentos_drift.csv"
)

if archivo_historial.exists():
    historial = pd.read_csv(archivo_historial)

    if not historial.empty:
        st.metric(
            "Experimentos registrados",
            len(historial)
        )

        st.dataframe(
            historial,
            use_container_width=True
        )

        # Comparación de RMSE
        st.subheader("Comparación del RMSE")

        historial_grafico = historial.dropna(
            subset=["rmse_original", "rmse_perturbado"]
        ).copy()

        if not historial_grafico.empty:
            historial_grafico["Experimento"] = [
                f"EXP-{i+1:02d}"
                for i in range(len(historial_grafico))
            ]

            st.bar_chart(
                historial_grafico.set_index("Experimento")[
                    ["rmse_original", "rmse_perturbado"]
                ]
            )

        else:
            st.info("No hay registros con RMSE para comparar.")

        st.download_button(
            "Descargar historial CSV",
            data=historial.to_csv(index=False).encode("utf-8-sig"),
            file_name="historial_experimentos_drift.csv",
            mime="text/csv"
        )
    else:
        st.info("El historial todavía está vacío.")
else:
    st.info("Todavía no se han guardado experimentos.")

st.divider()
st.header("Análisis comparativo de Data Drift")

archivo_comparativo = (
    Path(__file__).resolve().parent
    / "experimentos_drift.csv"
)

if archivo_comparativo.exists():

    df_comp = pd.read_csv(archivo_comparativo)

    columnas = [
        "sensor", "intensidad", "estado",
        "ks_perturbado", "rmse_original",
        "rmse_perturbado", "variacion_rmse_pct"
    ]

    if not df_comp.empty and all(
        c in df_comp.columns for c in columnas
    ):

        df_comp["intensidad"] = pd.to_numeric(
            df_comp["intensidad"], errors="coerce"
        )

        df_comp["variacion_rmse_pct"] = pd.to_numeric(
            df_comp["variacion_rmse_pct"], errors="coerce"
        )

        # Resumen de alertas
        st.subheader("Resumen de alertas")

        estados = df_comp["estado"].value_counts()

        c1, c2, c3 = st.columns(3)

        c1.metric("Normal", int(estados.get("NORMAL", 0)))
        c2.metric(
            "Advertencia",
            int(estados.get("ADVERTENCIA", 0))
        )
        c3.metric("Crítico", int(estados.get("CRÍTICO", 0)))

        # Comparación de sensores
        st.subheader("Variación del RMSE por sensor")

        df_grafico = df_comp.dropna(
            subset=["intensidad", "variacion_rmse_pct"]
        ).copy()

        if not df_grafico.empty:

            resumen = df_grafico.pivot_table(
                index="intensidad",
                columns="sensor",
                values="variacion_rmse_pct",
                aggfunc="mean"
            ).sort_index()

            st.line_chart(resumen)

            st.caption(
                "Variación porcentual del RMSE respecto "
                "al escenario original sin perturbación."
            )

        # Escenarios más afectados
        st.subheader("Escenarios con mayor degradación")

        ranking = df_comp.sort_values(
            "variacion_rmse_pct",
            ascending=False
        )

        st.dataframe(
            ranking[
                [
                    "sensor",
                    "intensidad",
                    "ks_perturbado",
                    "rmse_original",
                    "rmse_perturbado",
                    "variacion_rmse_pct",
                    "estado"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Evaluación de reentrenamiento gobernado")

        def evaluar_reentrenamiento(fila):
            ks = float(fila["ks_perturbado"])
            variacion = float(fila["variacion_rmse_pct"])

            if ks >= 0.30 and variacion >= 20:
                return "EVALUAR REENTRENAMIENTO"

            elif ks >= 0.30 or variacion >= 10:
                return "INVESTIGAR"

            else:
                return "MANTENER MODELO"


        df_decisiones = df_comp.copy()

        df_decisiones["decision_mlops"] = (
            df_decisiones.apply(
                evaluar_reentrenamiento,
                axis=1
            )
        )

        columnas_decision = [
            "sensor",
            "intensidad",
            "ks_perturbado",
            "variacion_rmse_pct",
            "estado",
            "decision_mlops"
        ]

        st.dataframe(
            df_decisiones[columnas_decision],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Descargar decisiones MLOps",
            data=df_decisiones.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="decisiones_mlops_fd001.csv",
            mime="text/csv"
        )
        st.subheader("Resumen de decisiones MLOps")

        conteo = df_decisiones["decision_mlops"].value_counts()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mantener modelo",
            int(conteo.get("MANTENER MODELO", 0))
        )

        col2.metric(
            "Investigar",
            int(conteo.get("INVESTIGAR", 0))
        )

        col3.metric(
            "Evaluar reentrenamiento",
            int(conteo.get("EVALUAR REENTRENAMIENTO", 0))
        )

        st.subheader("Escenarios candidatos a reentrenamiento")

        candidatos = df_decisiones[
            df_decisiones["decision_mlops"]
            == "EVALUAR REENTRENAMIENTO"
        ].copy()

        st.dataframe(
            candidatos[
                [
                    "sensor",
                    "intensidad",
                    "ks_perturbado",
                    "variacion_rmse_pct",
                    "decision_mlops"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        if not candidatos.empty:
            st.warning(
                "Se identificaron escenarios candidatos. "
                "El reentrenamiento requiere validación "
                "independiente antes de reemplazar el modelo."
            )
        else:
            st.success(
                "No se identificaron escenarios candidatos "
                "a reentrenamiento."
            )

    else:
        st.warning(
            "El archivo CSV está vacío o no contiene "
            "todas las columnas requeridas."
        )

else:
    st.info("Todavía no existe un historial de experimentos.")
st.subheader("Consolidación de resultados experimentales")

ruta_experimentos = (
    Path(__file__).resolve().parent
    / "experimentos_drift.csv"
)

if ruta_experimentos.exists():

    df_exp = pd.read_csv(ruta_experimentos)

    columnas = [
        "fecha",
        "dataset",
        "sensor",
        "intensidad",
        "ks_original",
        "ks_perturbado",
        "wasserstein_original",
        "wasserstein_perturbado",
        "rmse_original",
        "rmse_perturbado",
        "variacion_rmse_pct",
        "estado"
    ]

    faltantes = [
        c for c in columnas
        if c not in df_exp.columns
    ]

    if faltantes:
        st.error(
            f"Faltan columnas: {faltantes}"
        )
    else:
        df_resumen = df_exp[columnas].copy()

        df_resumen.insert(
            0,
            "Experimento",
            [
                f"DRIFT-{i+1:02d}"
                for i in range(len(df_resumen))
            ]
        )

        st.dataframe(
            df_resumen,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Descargar resultados consolidados",
            data=df_resumen.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="resultados_drift_fd001.csv",
            mime="text/csv"
        )

        st.success(
            f"Consolidación completada: "
            f"{len(df_resumen)} experimentos."
        )

else:
    st.warning(
        "No se encontró experimentos_drift.csv"
    )
st.divider()
st.header("Comparación de robustez V1 vs V2")

archivo_comparacion = (
    Path(__file__).resolve().parent
    / "experimentos_drift.csv"
)

if archivo_comparacion.exists():

    df_comparacion = pd.read_csv(archivo_comparacion)

    columnas = [
        "version_modelo",
        "sensor",
        "intensidad",
        "variacion_rmse_pct"
    ]

    if all(c in df_comparacion.columns for c in columnas):

        df_comparacion = df_comparacion.copy()

        df_comparacion["variacion_rmse_pct"] = pd.to_numeric(
            df_comparacion["variacion_rmse_pct"],
            errors="coerce"
        )

        df_comparacion = df_comparacion.dropna(
            subset=["variacion_rmse_pct"]
        )

        tabla = df_comparacion.pivot_table(
            index=["sensor", "intensidad"],
            columns="version_modelo",
            values="variacion_rmse_pct",
            aggfunc="mean"
        )

        if {"V1", "V2"}.issubset(tabla.columns):

            tabla = tabla.dropna(subset=["V1", "V2"]).copy()

            tabla["Mejora V2 (pp)"] = (
                tabla["V1"] - tabla["V2"]
            )

            st.subheader("Comparación por escenario")
            st.dataframe(
                tabla.round(3),
                use_container_width=True
            )

            st.subheader("Degradación del RMSE")

            tabla_grafico = tabla[["V1", "V2"]].reset_index()

            tabla_grafico["Escenario"] = (
                tabla_grafico["sensor"].astype(str)
                + " ("
                + tabla_grafico["intensidad"].astype(str)
                + ")"
            )

            tabla_grafico = tabla_grafico.set_index("Escenario")

            st.bar_chart(
                tabla_grafico[["V1", "V2"]]
            )

            if not tabla.empty:

                mejora_media = tabla["Mejora V2 (pp)"].mean()

                st.metric(
                    "Reducción media de degradación (pp)",
                    f"{mejora_media:.2f}"
                )

                if (tabla["Mejora V2 (pp)"] > 0).all():
                    st.success(
                        "V2 presenta menor degradación "
                        "en todos los escenarios comparados."
                    )
                else:
                    st.warning(
                        "V2 no mejora todos los escenarios."
                    )
            else:
                st.info("No existen escenarios comparables.")

        else:
            st.warning(
                "Se necesitan registros de V1 y V2."
            )

    else:
        st.warning(
            "Faltan columnas necesarias en el historial."
        )

else:
    st.info("Todavía no existe historial de experimentos.")    
st.subheader("Evaluación de promoción del modelo V2")

rmse_v1 = 17.555
rmse_v2 = 16.637

r2_v1 = 0.808
r2_v2 = 0.828

criterio_rmse = rmse_v2 < rmse_v1
criterio_r2 = r2_v2 >= r2_v1
criterio_robustez = (
    not tabla.empty
    and (tabla["Mejora V2 (pp)"] > 0).all()
)

criterios = pd.DataFrame({
    "Criterio": [
        "Mejora del RMSE",
        "Mejora o mantenimiento del R²",
        "Menor degradación en escenarios evaluados"
    ],
    "Cumple": [
        criterio_rmse,
        criterio_r2,
        criterio_robustez
    ]
})

st.dataframe(
    criterios,
    hide_index=True,
    use_container_width=True
)

if criterios["Cumple"].all():
    st.success(
        "V2 CANDIDATO A PROMOCIÓN. "
        "Cumple los criterios experimentales. "
        "Requiere validación independiente antes de producción."
    )
else:
    st.warning(
        "V2 NO CUMPLE TODOS LOS CRITERIOS. "
        "Se requiere revisión antes de considerar su promoción."
    )
import json

decision_final = (
    "CANDIDATO A PROMOCION"
    if criterios["Cumple"].all()
    else "REQUIERE REVISION"
)

evidencia = {
    "fecha_evaluacion": datetime.now().isoformat(
        timespec="seconds"
    ),
    "dataset": "NASA C-MAPSS FD001",
    "modelo_actual": "V1",
    "modelo_candidato": "V2",
    "rmse_v1": rmse_v1,
    "rmse_v2": rmse_v2,
    "r2_v1": r2_v1,
    "r2_v2": r2_v2,
    "escenarios_comparados": len(tabla),
    "reduccion_media_degradacion_pp": round(
        float(tabla["Mejora V2 (pp)"].mean()), 4
    ),
    "criterios": {
        "mejora_rmse": bool(criterio_rmse),
        "mejora_r2": bool(criterio_r2),
        "mejora_robustez": bool(criterio_robustez)
    },
    "decision": decision_final,
    "validacion_independiente": "PENDIENTE",
    "despliegue_produccion": "NO AUTORIZADO"
}

st.subheader("Evidencia de decisión MLOps")

st.json(evidencia)

st.download_button(
    "Descargar evidencia de promoción (JSON)",
    data=json.dumps(
        evidencia,
        indent=4,
        ensure_ascii=False
    ),
    file_name="decision_promocion_v2.json",
    mime="application/json"
)
import sys
import sklearn
import shap
import json

st.divider()
st.subheader("Reporte consolidado de validación MLOps")

# Preparar escenarios experimentales
escenarios_reporte = []

for indice, fila in tabla.iterrows():

    escenarios_reporte.append({
        "sensor": str(indice[0]),
        "intensidad": float(indice[1]),
        "degradacion_v1_pct": round(float(fila["V1"]), 4),
        "degradacion_v2_pct": round(float(fila["V2"]), 4),
        "mejora_v2_pp": round(
            float(fila["Mejora V2 (pp)"]), 4
        )
    })

# Construir reporte
reporte_mlops = {
    "proyecto": (
        "Arquitectura MLOps reproducible "
        "para mantenimiento predictivo"
    ),
    "dataset": "NASA C-MAPSS FD001",
    "fecha_reporte": datetime.now().isoformat(
        timespec="seconds"
    ),

    "evaluacion_predictiva": {
        "V1": {
            "RMSE": 17.555,
            "MAE": 12.317,
            "R2": 0.808,
            "NASA_Score": 987.0
        },
        "V2": {
            "RMSE": 16.637,
            "MAE": 12.641,
            "R2": 0.828,
            "NASA_Score": 595.8
        },
        "metodologia": (
            "Evaluacion sobre el ultimo ciclo "
            "de 100 motores de prueba"
        )
    },

    "data_drift": {
        "tipo": "Perturbacion artificial de sensores",
        "escenarios": escenarios_reporte,
        "reduccion_media_degradacion_pp": round(
            float(tabla["Mejora V2 (pp)"].mean()), 4
        )
    },

    "decision_mlops": evidencia,

    "entorno": {
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "shap": shap.__version__,
        "streamlit": st.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__
    },

    "limitaciones": [
        "Evaluacion limitada al dataset FD001",
        "Solo dos escenarios de perturbacion",
        "No se ha demostrado Concept Drift real",
        "Validacion independiente pendiente",
        "Despliegue productivo no autorizado"
    ]
}

# Visualizar resumen
st.metric(
    "Escenarios consolidados",
    len(escenarios_reporte)
)

st.success(
    "Reporte consolidado generado correctamente."
)

# Descargar reporte
st.download_button(
    "Descargar reporte consolidado MLOps (JSON)",
    data=json.dumps(
        reporte_mlops,
        indent=4,
        ensure_ascii=False
    ),
    file_name="reporte_validacion_mlops_fd001.json",
    mime="application/json",
    key="descargar_reporte_mlops"
)
st.divider()
st.caption("Prototipo de investigación local • Datos: NASA C-MAPSS FD001 • Modelos y resultados: usuario • No usar para mantenimiento real")


