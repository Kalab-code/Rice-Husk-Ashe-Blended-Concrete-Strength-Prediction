
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# RICE HUSK ASH CONCRETE STRENGTH PREDICTOR
# Optimized XGBoost Models: M1 and M2
# ============================================================

st.set_page_config(
    page_title="Rice Husk Ash Concrete Strength Predictor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

M1_MODEL_PATH = BASE_DIR / "M1_XGBoost.pkl"
M2_MODEL_PATH = BASE_DIR / "M2_XGBoost.pkl"


# ============================================================
# EXACT FEATURE NAMES FROM YOUR TRAINED MODELS
# ============================================================

M1_FEATURES = [
    "w/b(-)",
    "OPC (Kg/m3)",
    "Rice Husk Ash  (Kg/m3)",
    "Course Aggregate ((Kg/m3)",
    "Fine Aggregate   (Kg/m3)",
    "Superplasticizer  (Kg/m3)",
    "Test age(t)"
]

M2_FEATURES = [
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
]


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_model(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing model file: {path.name}"
        )

    with open(path, "rb") as file:
        model = pickle.load(file)

    return model


try:

    model_m1 = load_model(M1_MODEL_PATH)
    model_m2 = load_model(M2_MODEL_PATH)

    models_loaded = True

except Exception as error:

    models_loaded = False
    model_m1 = None
    model_m2 = None

    st.error(f"Model loading error: {error}")


# ============================================================
# VERIFY MODEL FEATURES
# ============================================================

def verify_model(model, expected_features, model_name):

    actual_features = list(model.feature_names_in_)

    if actual_features != expected_features:
        raise ValueError(
            f"{model_name} feature names or order do not match."
        )


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_strength(model, values, features, model_name):

    verify_model(model, features, model_name)

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = model.predict(input_data)

    result = float(np.asarray(prediction).reshape(-1)[0])

    if not np.isfinite(result):
        raise ValueError("Invalid prediction returned by model.")

    return result


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #edf7ff 0%,
        #ffffff 50%,
        #eaf8ef 100%
    );
}

.block-container {
    max-width: 1600px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        105deg,
        #063b78,
        #075c91,
        #087c53
    );
    padding: 28px 15px;
    border-radius: 16px;
    text-align: center;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: clamp(25px, 3vw, 36px);
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: white;
    font-size: 17px;
    font-style: italic;
}

.hero-badge {
    display: inline-block;
    background: #279b35;
    color: white;
    padding: 9px 20px;
    border-radius: 25px;
    font-weight: bold;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.96);
    border-radius: 15px;
}

.m1-header {
    background: linear-gradient(90deg,#064b91,#0784c9);
    color: white;
    padding: 17px;
    border-radius: 10px;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 15px;
}

.m2-header {
    background: linear-gradient(90deg,#006c4b,#079b51);
    color: white;
    padding: 17px;
    border-radius: 10px;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 15px;
}

.panel-subtitle {
    font-size: 13px;
    font-weight: 500;
    font-style: italic;
}

.section-m1 {
    background: #e0f1ff;
    color: #073f79;
    padding: 10px;
    border-radius: 8px;
    font-weight: 800;
    margin: 12px 0;
}

.section-m2 {
    background: #e0f6e9;
    color: #07543b;
    padding: 10px;
    border-radius: 8px;
    font-weight: 800;
    margin: 12px 0;
}

div.stButton > button {
    width: 100%;
    min-height: 52px;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 800;
    color: white;
    background: linear-gradient(90deg,#064b91,#0784c9);
    border: none;
}

div.stButton > button:hover {
    color: white;
    filter: brightness(1.1);
}

.result-m1 {
    background: #e5f5ff;
    border: 2px solid #1685d1;
    border-radius: 12px;
    text-align: center;
    padding: 18px;
    color: #063f7e;
    margin-top: 15px;
}

.result-m2 {
    background: #e5f8ec;
    border: 2px solid #159957;
    border-radius: 12px;
    text-align: center;
    padding: 18px;
    color: #08643e;
    margin-top: 15px;
}

.result-value {
    font-size: 38px;
    font-weight: 900;
    line-height: 1.4;
}

.footer {
    background: white;
    padding: 17px;
    border-radius: 12px;
    text-align: center;
    margin-top: 22px;
    border: 1px solid #d5e5ed;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown("""
<div class="hero">

<h1>🌾 Rice Husk Ash Concrete Strength Predictor</h1>

<p>
Machine Learning-Based Prediction of Concrete Compressive Strength
</p>

<span class="hero-badge">
Optimized XGBoost Models | M1 and M2
</span>

</div>
""", unsafe_allow_html=True)


# ============================================================
# TWO-PANEL INTERFACE
# ============================================================

panel1, panel2 = st.columns(2, gap="large")


# ============================================================
# MODEL 1: CONVENTIONAL MIX DESIGN
# ============================================================

with panel1:

    with st.container(border=True):

        st.markdown("""
        <div class="m1-header">
        🧱 MODEL 1 (M1)
        <div class="panel-subtitle">
        Conventional Concrete Mix-Design Parameters
        </div>
        </div>

        <div class="section-m1">
        🧪 INPUT PARAMETERS
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            m1_wb = st.number_input(
                "Water-to-Binder Ratio (w/b)",
                min_value=0.0,
                value=0.40,
                step=0.01,
                format="%.2f",
                key="m1_wb"
            )

            m1_opc = st.number_input(
                "OPC (kg/m³)",
                min_value=0.0,
                value=350.0,
                step=5.0,
                key="m1_opc"
            )

            m1_rha = st.number_input(
                "Rice Husk Ash (kg/m³)",
                min_value=0.0,
                value=50.0,
                step=5.0,
                key="m1_rha"
            )

            m1_ca = st.number_input(
                "Coarse Aggregate (kg/m³)",
                min_value=0.0,
                value=1000.0,
                step=10.0,
                key="m1_ca"
            )

        with col2:

            m1_fa = st.number_input(
                "Fine Aggregate (kg/m³)",
                min_value=0.0,
                value=750.0,
                step=10.0,
                key="m1_fa"
            )

            m1_sp = st.number_input(
                "Superplasticizer (kg/m³)",
                min_value=0.0,
                value=5.0,
                step=0.5,
                key="m1_sp"
            )

            m1_age = st.number_input(
                "Test Age (days)",
                min_value=1,
                value=28,
                step=1,
                key="m1_age"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        predict_m1 = st.button(
            "▦ PREDICT COMPRESSIVE STRENGTH — M1",
            key="predict_m1"
        )

        if predict_m1:

            if models_loaded:

                m1_values = [
                    m1_wb,
                    m1_opc,
                    m1_rha,
                    m1_ca,
                    m1_fa,
                    m1_sp,
                    m1_age
                ]

                try:

                    result_m1 = predict_strength(
                        model_m1,
                        m1_values,
                        M1_FEATURES,
                        "M1"
                    )

                    st.session_state["m1_result"] = result_m1

                except Exception as error:

                    st.error(f"M1 prediction error: {error}")

        if "m1_result" in st.session_state:

            st.markdown(f"""
            <div class="result-m1">

            <div style="font-size:19px;font-weight:800;">
            ✓ Predicted Compressive Strength
            </div>

            <div class="result-value">
            {st.session_state["m1_result"]:.2f} MPa
            </div>

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-m1">

            <div style="font-size:19px;font-weight:800;">
            Predicted Compressive Strength
            </div>

            <div class="result-value">
            -- MPa
            </div>

            </div>
            """, unsafe_allow_html=True)


# ============================================================
# MODEL 2: MIX DESIGN + RHA CHARACTERISTICS
# ============================================================

with panel2:

    with st.container(border=True):

        st.markdown("""
        <div class="m2-header">
        ⚛ MODEL 2 (M2)
        <div class="panel-subtitle">
        Mix-Design Parameters + RHA Material Characteristics
        </div>
        </div>
        """, unsafe_allow_html=True)

        mix_col, rha_col = st.columns([1.05, 1])

        # ----------------------------------------------------
        # A. MIX PROPORTIONS
        # ----------------------------------------------------

        with mix_col:

            st.markdown("""
            <div class="section-m2">
            🧪 A. MIX PROPORTIONS
            </div>
            """, unsafe_allow_html=True)

            m2_wb = st.number_input(
                "Water-to-Binder Ratio (w/b)",
                min_value=0.0,
                value=0.40,
                step=0.01,
                format="%.2f",
                key="m2_wb"
            )

            m2_opc = st.number_input(
                "OPC (kg/m³)",
                min_value=0.0,
                value=350.0,
                step=5.0,
                key="m2_opc"
            )

            m2_rha = st.number_input(
                "Rice Husk Ash (kg/m³)",
                min_value=0.0,
                value=50.0,
                step=5.0,
                key="m2_rha"
            )

            m2_ca = st.number_input(
                "Coarse Aggregate (kg/m³)",
                min_value=0.0,
                value=1000.0,
                step=10.0,
                key="m2_ca"
            )

            m2_fa = st.number_input(
                "Fine Aggregate (kg/m³)",
                min_value=0.0,
                value=750.0,
                step=10.0,
                key="m2_fa"
            )

            m2_sp = st.number_input(
                "Superplasticizer (kg/m³)",
                min_value=0.0,
                value=5.0,
                step=0.5,
                key="m2_sp"
            )

            m2_age = st.number_input(
                "Test Age (days)",
                min_value=1,
                value=28,
                step=1,
                key="m2_age"
            )

        # ----------------------------------------------------
        # B. RHA CHARACTERISTICS
        # ----------------------------------------------------

        with rha_col:

            st.markdown("""
            <div class="section-m2">
            🧪 B. RHA CHARACTERISTICS
            </div>
            """, unsafe_allow_html=True)

            m2_cao = st.number_input(
                "CaO (%)",
                min_value=0.0,
                value=1.0,
                step=0.1,
                key="m2_cao"
            )

            m2_sio2 = st.number_input(
                "SiO₂ (%)",
                min_value=0.0,
                value=90.0,
                step=0.5,
                key="m2_sio2"
            )

            m2_al2o3 = st.number_input(
                "Al₂O₃ (%)",
                min_value=0.0,
                value=1.0,
                step=0.1,
                key="m2_al2o3"
            )

            m2_fe2o3 = st.number_input(
                "Fe₂O₃ (%)",
                min_value=0.0,
                value=1.0,
                step=0.1,
                key="m2_fe2o3"
            )

            m2_mgo = st.number_input(
                "MgO (%)",
                min_value=0.0,
                value=0.5,
                step=0.1,
                key="m2_mgo"
            )

            m2_loi = st.number_input(
                "LOI (%)",
                min_value=0.0,
                value=5.0,
                step=0.5,
                key="m2_loi"
            )

            m2_bet = st.number_input(
                "BET (m²/g)",
                min_value=0.0,
                value=20.0,
                step=1.0,
                key="m2_bet"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        predict_m2 = st.button(
            "▦ PREDICT COMPRESSIVE STRENGTH — M2",
            key="predict_m2"
        )

        if predict_m2:

            if models_loaded:

                m2_values = [
                    m2_wb,
                    m2_opc,
                    m2_rha,
                    m2_ca,
                    m2_fa,
                    m2_sp,
                    m2_age,
                    m2_cao,
                    m2_sio2,
                    m2_al2o3,
                    m2_fe2o3,
                    m2_mgo,
                    m2_loi,
                    m2_bet
                ]

                try:

                    result_m2 = predict_strength(
                        model_m2,
                        m2_values,
                        M2_FEATURES,
                        "M2"
                    )

                    st.session_state["m2_result"] = result_m2

                except Exception as error:

                    st.error(f"M2 prediction error: {error}")

        if "m2_result" in st.session_state:

            st.markdown(f"""
            <div class="result-m2">

            <div style="font-size:19px;font-weight:800;">
            ✓ Predicted Compressive Strength
            </div>

            <div class="result-value">
            {st.session_state["m2_result"]:.2f} MPa
            </div>

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-m2">

            <div style="font-size:19px;font-weight:800;">
            Predicted Compressive Strength
            </div>

            <div class="result-value">
            -- MPa
            </div>

            </div>
            """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

🌍 <b>Sustainable Construction for a Greener Future</b>

<br><br>

📊 RHA Concrete Research Application

<br>

M1: Conventional Mix Design |
M2: Mix Design + RHA Characteristics

<br><br>

<small>
Predictions are model estimates and should be interpreted
within the range and limitations of the training dataset.
</small>

</div>
""", unsafe_allow_html=True)
