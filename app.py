
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Concrete Strength Prediction",
    page_icon="🏗️",
    layout="centered"
)

# Application title
st.title("🏗️ Concrete Compressive Strength Prediction")
st.write(
    "Predict concrete compressive strength using optimized "
    "XGBoost machine-learning models."
)

# Load trained models
@st.cache_resource
def load_models():
    model1 = joblib.load("M1_XGBoost.pkl")
    model2 = joblib.load("M2_XGBoost.pkl")
    return model1, model2

try:
    model1, model2 = load_models()
except Exception as e:
    st.error("Could not load the trained models. Please check that both model files are uploaded.")
    st.stop()

# Model selection
st.subheader("Select Prediction Model")

model_choice = st.radio(
    "Choose a model:",
    ["Model 1 (M1)", "Model 2 (M2)"]
)

st.subheader("Concrete Mix Design Parameters")

# Common inputs
wb = st.number_input("Water-to-binder ratio", min_value=0.0, value=0.40, step=0.01)
opc = st.number_input("OPC (kg/m³)", min_value=0.0, value=350.0)
rha = st.number_input("Rice Husk Ash (kg/m³)", min_value=0.0, value=50.0)
ca = st.number_input("Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0)
fa = st.number_input("Fine Aggregate (kg/m³)", min_value=0.0, value=750.0)
sp = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, value=5.0)
age = st.number_input("Test age (days)", min_value=1, value=28)

# M1 prediction
if model_choice == "Model 1 (M1)":

    input_data = pd.DataFrame([[
        wb, opc, rha, ca, fa, sp, age
    ]], columns=[
        "w/b(-)",
        "OPC (Kg/m3)",
        "Rice Husk Ash  (Kg/m3)",
        "Course Aggregate ((Kg/m3)",
        "Fine Aggregate   (Kg/m3)",
        "Superplasticizer  (Kg/m3)",
        "Test age(t)"
    ])

# M2 prediction
else:
    st.subheader("Rice Husk Ash Material Characteristics")

    cao = st.number_input("CaO (%)", min_value=0.0, value=1.0)
    sio2 = st.number_input("SiO2 (%)", min_value=0.0, value=90.0)
    al2o3 = st.number_input("Al2O3 (%)", min_value=0.0, value=1.0)
    fe2o3 = st.number_input("Fe2O3 (%)", min_value=0.0, value=1.0)
    mgo = st.number_input("MgO (%)", min_value=0.0, value=0.5)
    loi = st.number_input("LOI (%)", min_value=0.0, value=5.0)
    bet = st.number_input("BET (m²/g)", min_value=0.0, value=20.0)

    input_data = pd.DataFrame([[
        wb, opc, rha, ca, fa, sp, age,
        cao, sio2, al2o3, fe2o3, mgo, loi, bet
    ]], columns=[
        "w/b(-)",
        "OPC (Kg/m3)",
        "Rice Husk Ash  (Kg/m3)",
        "Course Aggregate ((Kg/m3)",
        "Fine Aggregate   (Kg/m3)",
        "Superplasticizer  (Kg/m3)",
        "Test age(t)",
        "CaO (%)",
        "SiO2 (%)",
        "Al2O3 (%)",
        "Fe2O3 (%)",
        "MgO (%)",
        "LOI (%)",
        "BET (m2/g)"
    ])

# Prediction button
if st.button("Predict Compressive Strength"):

    if model_choice == "Model 1 (M1)":
        prediction = model1.predict(input_data)[0]
    else:
        prediction = model2.predict(input_data)[0]

    st.success("Prediction completed!")
    st.metric(
        label="Predicted Compressive Strength",
        value=f"{prediction:.2f} MPa"
    )

st.caption(
    "Note: Predictions are estimates from the trained machine-learning models. "
    "Use input values within the models' training ranges."
)
