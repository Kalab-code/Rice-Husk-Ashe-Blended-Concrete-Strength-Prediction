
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
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

M1_MODEL_PATH = BASE_DIR / "M1_XGBoost.pkl"
M2_MODEL_PATH = BASE_DIR / "M2_XGBoost.pkl"


# ============================================================
# MODEL INPUT FEATURES
# IMPORTANT: Must match the original training feature order.
# ============================================================

M1_FEATURES = [
    "W/B",
    "OPC",
    "RHA",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Superplasticizer",
    "Curing_Age"
]

M2_FEATURES = [
    "W/B",
    "OPC",
    "RHA",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Superplasticizer",
    "Curing_Age",
    "CaO",
    "SiO2",
    "Al2O3",
    "Fe2O3",
    "MgO",
    "LOI",
    "BET"
]


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_model(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path.name}"
        )

    with open(path, "rb") as file:
        model = pickle.load(file)

    return model


try:

    model_m1 = load_model(M1_MODEL_PATH)
    model_m2 = load_model(M2_MODEL_PATH)

    models_loaded = True

except Exception as e:

    models_loaded = False
    model_m1 = None
    model_m2 = None

    st.error(f"Model loading error: {e}")


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_strength(model, values, features):

    expected = getattr(model, "n_features_in_", None)

    if expected is not None and expected != len(features):
        raise ValueError(
            f"Model expects {expected} features, "
            f"but application provides {len(features)}."
        )

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = model.predict(input_data)

    return float(np.asarray(prediction).reshape(-1)[0])


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #edf7ff,
        #ffffff,
        #eaf8ef
    );
}

.block-container {
    max-width: 1600px;
    padding-top: 1rem;
}

.hero {
    background: linear-gradient(
        105deg,
        #063b78,
        #075c91,
        #087c53
    );

    padding: 28px;
    border-radius: 16px;
    text-align: center;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: white;
    font-size: 18px;
    font-style: italic;
}

.hero span {
    background: #279b35;
    padding: 9px 20px;
    border-radius: 25px;
    font-weight: bold;
}

.panel {
    background: white;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.12);
    min-height: 100%;
}

.m1-panel {
    border: 2px solid #b5d9f2;
    border-top: 7px solid #0874c5;
}

.m2-panel {
    border: 2px solid #b5e4c8;
    border-top: 7px solid #07834d;
}

.m1-header {
    background: linear-gradient(90deg,#064b91,#0784c9);
    color: white;
    padding: 17px;
    border-radius: 10px;
    font-size: 25px;
    font-weight: bold;
}

.m2-header {
    background: linear-gradient(90deg,#006c4b,#079b51);
    color: white;
    padding: 17px;
    border-radius: 10px;
    font-size: 25px;
    font-weight: bold;
}

.section-m1 {
    background: #e0f1ff;
    color: #073f79;
    padding: 10px;
    border-radius: 8px;
    font-weight: bold;
    margin-top: 12px;
}

.section-m2 {
    background: #e0f6e9;
    color: #07543b;
    padding: 10px;
    border-radius: 8px;
    font-weight: bold;
    margin-top: 12px;
}

div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 10px;
    font-weight: bold;
    font-size: 16px;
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
    margin-top: 12px;
}

.result-m2 {
    background: #e5f8ec;
    border: 2px solid #159957;
    border-radius: 12px;
    text-align: center;
    padding: 18px;
    color: #08643e;
    margin-top: 12px;
}

.result-value {
    font-size: 38px;
    font-weight: 900;
}

.footer {
    background: white;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    margin-top: 20px;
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

<span>
Optimized XGBoost Models | M1 and M2
</span>

</div>
""", unsafe_allow_html=True)


# ============================================================
# TWO-PANEL LAYOUT
# ============================================================

panel1, panel2 = st.columns(2, gap="large")


# ============================================================
# MODEL 1 - CONVENTIONAL MIX DESIGN
# ============================================================

with panel1:

    with st.container(border=True):

        st.markdown("""
        <div class="m1-header">
        🧱 MODEL 1 (M1)
        <br>
        <small>Conventional Concrete Mix-Design Parameters</small>
        </div>

        <div class="section-m1">
        🧪 Input Parameters
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            m1_wb = st.number_input(
                "Water-to-Binder Ratio (w/b)",
                min_value=0.0,
                value=0.40,
                step=0.01,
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
            "▦  PREDICT COMPRESSIVE STRENGTH — M1",
            key="predict_m1"
        )

        if predict_m1:

            if models_loaded:

                try:

                    m1_values = [
                        m1_wb,
                        m1_opc,
                        m1_rha,
                        m1_ca,
                        m1_fa,
                        m1_sp,
                        m1_age
                    ]

                    result_m1 = predict_strength(
                        model_m1,
                        m1_values,
                        M1_FEATURES
                    )

                    st.session_state["m1_result"] = result_m1

                except Exception as e:

                    st.error(f"M1 prediction error: {e}")

        if "m1_result" in st.session_state:

            st.markdown(f"""
            <div class="result-m1">

            <div style="font-size:20px;font-weight:bold;">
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

            <div style="font-size:20px;font-weight:bold;">
            Predicted Compressive Strength
            </div>

            <div class="result-value">
            -- MPa
            </div>

            </div>
            """, unsafe_allow_html=True)


# ============================================================
# MODEL 2 - MIX DESIGN + RHA CHARACTERISTICS
# ============================================================

with panel2:

    with st.container(border=True):

        st.markdown("""
        <div class="m2-header">
        ⚛ MODEL 2 (M2)
        <br>
        <small>Mix-Design Parameters + RHA Material Characteristics</small>
        </div>
        """, unsafe_allow_html=True)

        mix_col, rha_col = st.columns([1.05, 1])

        # ----------------------------------------------------
        # A. MIX PROPORTIONS
        # ----------------------------------------------------

        with mix_col:

            st.markdown("""
            <div class="section-m2">
            🧪 A. Mix Proportions
            </div>
            """, unsafe_allow_html=True)

            m2_wb = st.number_input(
                "Water-to-Binder Ratio (w/b)",
                min_value=0.0,
                value=0.40,
                step=0.01,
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
        # B. RHA MATERIAL CHARACTERISTICS
        # ----------------------------------------------------

        with rha_col:

            st.markdown("""
            <div class="section-m2">
            🧪 B. RHA Characteristics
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
            "▦  PREDICT COMPRESSIVE STRENGTH — M2",
            key="predict_m2"
        )

        if predict_m2:

            if models_loaded:

                try:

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

                    result_m2 = predict_strength(
                        model_m2,
                        m2_values,
                        M2_FEATURES
                    )

                    st.session_state["m2_result"] = result_m2

                except Exception as e:

                    st.error(f"M2 prediction error: {e}")

        if "m2_result" in st.session_state:

            st.markdown(f"""
            <div class="result-m2">

            <div style="font-size:20px;font-weight:bold;">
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

            <div style="font-size:20px;font-weight:bold;">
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

&nbsp; | &nbsp;

📊 <b>RHA Concrete Research Application</b>

&nbsp; | &nbsp;

M1: Conventional Mix Design

&nbsp; | &nbsp;

M2: Mix Design + RHA Characteristics

<br><br>

<small>
Predictions are estimates and should be interpreted within
the training data range and model limitations.
</small>

</div>
""", unsafe_allow_html=True)
