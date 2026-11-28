import os
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

st.set_page_config(
    page_title="Panel de Salud & ML",
    page_icon="🏥",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_URL_ESTUDIANTE = os.getenv(
    "DATABASE_URL_ESTUDIANTE",
    "postgresql://estudiante:Salud2026*@ep-patient-dream-bcbryqye-pooler.c-16.us-east-1.aws.neon.tech/neondb?sslmode=require",
)


@st.cache_resource
def get_engine():
    if not DATABASE_URL_ESTUDIANTE:
        return None
    url = DATABASE_URL_ESTUDIANTE
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return create_engine(url)


@st.cache_resource
def cargar_modelo(nombre_archivo):
    ruta = os.path.join(BASE_DIR, nombre_archivo)
    if not os.path.exists(ruta):
        return None
    return joblib.load(ruta)


engine = get_engine()

st.title("🏥 Plataforma de Inteligencia Clínica y Predicciones en Salud")

st.sidebar.header("Navegación del Taller")
opcion = st.sidebar.radio(
    "Selecciona un Módulo:",
    [
        "1. Monitor de Citas en Vivo",
        "2. Predictor de Cancelación de Citas",
        "3. Clasificador de Riesgo de Paciente",
        "4. Calculadora de Costos de Cita",
    ],
)

if opcion == "1. Monitor de Citas en Vivo":
    st.subheader("📊 Citas Registradas en el Sistema")
    if engine:
        try:
            with engine.connect() as conn:
                df = pd.read_sql(
                    "SELECT id_cita, fecha_hora, dias_anticipacion, es_telemedicina, estado, costo_total FROM citas ORDER BY id_cita DESC LIMIT 20;",
                    conn,
                )
            col1, col2, col3 = st.columns(3)
            col1.metric("Citas mostradas", len(df))
            col2.metric("Telemedicina", int(df["es_telemedicina"].sum()))
            col3.metric("Costo promedio", f"$ {df['costo_total'].mean():,.0f} COP")
            st.dataframe(df, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Error al consultar la base de datos: {exc}")
    else:
        st.error("DATABASE_URL_ESTUDIANTE no configurada.")

elif opcion == "2. Predictor de Cancelación de Citas":
    st.subheader("🔮 Predecir Probabilidad de Cancelación de Cita")
    col1, col2 = st.columns(2)
    with col1:
        anticipacion = st.slider("Días de anticipación:", min_value=1, max_value=60, value=15)
        hora = st.slider("Hora de la cita (formato 24h):", min_value=7, max_value=20, value=10)
        telemedicina = st.checkbox("¿Es consulta por telemedicina?")
    with col2:
        edad = st.number_input("Edad del paciente:", min_value=0, max_value=110, value=35)
        estrato = st.selectbox("Estrato socioeconómico:", [1, 2, 3, 4, 5, 6])

    if st.button("Calcular Riesgo de Cancelación", type="primary"):
        modelo = cargar_modelo("modelo_citas.joblib")
        if modelo is None:
            st.error("No se encontró 'modelo_citas.joblib'.")
        else:
            X_in = pd.DataFrame(
                [
                    {
                        "dias_anticipacion": anticipacion,
                        "es_telemedicina": int(telemedicina),
                        "hora_cita": hora,
                        "edad": edad,
                        "estrato": estrato,
                    }
                ]
            )
            prob_cancel = float(modelo.predict_proba(X_in)[0][1])
            pred = int(modelo.predict(X_in)[0])
            st.metric("Probabilidad de Cancelación", f"{prob_cancel:.1%}")
            st.progress(min(max(prob_cancel, 0.0), 1.0))
            if pred == 1:
                st.warning("⚠️ Alta probabilidad de cancelación. Se recomienda confirmar la cita.")
            else:
                st.success("✅ Es probable que la cita sea completada.")

elif opcion == "3. Clasificador de Riesgo de Paciente":
    st.subheader("🩺 Estratificación de Riesgo Clínico (Bajo / Medio / Alto)")
    col1, col2 = st.columns(2)
    with col1:
        edad_p = st.number_input("Edad del paciente (años):", min_value=0, max_value=110, value=45)
        imc = st.number_input("Índice de Masa Corporal (IMC):", min_value=10.0, max_value=60.0, value=25.0)
        tiene_hipertension = st.checkbox("Diagnóstico de Hipertensión")
    with col2:
        presion_sistolica = st.number_input("Presión Sistólica (mmHg):", min_value=80.0, max_value=240.0, value=120.0)
        glucosa = st.number_input("Nivel de Glucosa (mg/dL):", min_value=60.0, max_value=350.0, value=95.0)
        tiene_diabetes = st.checkbox("Diagnóstico de Diabetes")

    if st.button("Clasificar Nivel de Riesgo", type="primary"):
        modelo = cargar_modelo("modelo_riesgo.joblib")
        if modelo is None:
            st.error("No se encontró 'modelo_riesgo.joblib'.")
        else:
            X_in = pd.DataFrame(
                [
                    {
                        "edad": edad_p,
                        "imc": imc,
                        "hipertension": int(tiene_hipertension),
                        "diabetes": int(tiene_diabetes),
                        "presion_sistolica": presion_sistolica,
                        "nivel_glucosa": glucosa,
                    }
                ]
            )
            riesgo = modelo.predict(X_in)[0]
            probs = modelo.predict_proba(X_in)[0]
            if riesgo == "Alto":
                st.error(f"🚨 Nivel de Riesgo Estimado: **{riesgo}**")
            elif riesgo == "Medio":
                st.warning(f"⚠️ Nivel de Riesgo Estimado: **{riesgo}**")
            else:
                st.success(f"✅ Nivel de Riesgo Estimado: **{riesgo}**")
            df_probs = pd.DataFrame(
                {"Nivel": modelo.classes_, "Probabilidad": [f"{p:.1%}" for p in probs]}
            )
            st.dataframe(df_probs, width="stretch", hide_index=True)

elif opcion == "4. Calculadora de Costos de Cita":
    st.subheader("💰 Estimador de Costo Total de la Consulta Médica")
    col1, col2 = st.columns(2)
    with col1:
        tarifa_base = st.number_input(
            "Tarifa base de la especialidad ($):",
            min_value=30000.0,
            max_value=300000.0,
            value=80000.0,
            step=5000.0,
        )
        duracion = st.slider("Duración estimada (minutos):", min_value=10, max_value=120, value=30)
        telemedicina_c = st.checkbox("Consulta por telemedicina")
    with col2:
        experiencia = st.slider("Años de experiencia del especialista:", min_value=1, max_value=40, value=10)
        estrato_c = st.selectbox("Estrato socioeconómico del paciente:", [1, 2, 3, 4, 5, 6])

    if st.button("Estimar Costo", type="primary"):
        modelo = cargar_modelo("modelo_costo.joblib")
        if modelo is None:
            st.error("No se encontró 'modelo_costo.joblib'.")
        else:
            X_in = pd.DataFrame(
                [
                    {
                        "tarifa_base": tarifa_base,
                        "duracion_min": duracion,
                        "anios_experiencia": experiencia,
                        "estrato": estrato_c,
                        "es_telemedicina": int(telemedicina_c),
                    }
                ]
            )
            costo_est = float(modelo.predict(X_in)[0])
            st.metric("Costo Total Estimado", f"$ {costo_est:,.0f} COP")
