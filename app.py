
import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Concrete Strength Prediction",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent

# ==================================================
# 2. LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():
    model_1 = joblib.load(BASE_DIR / "M1_XGBoost.pkl")
    model_2 = joblib.load(BASE_DIR / "M2_XGBoost.pkl")
    return model_1, model_2


# ==================================================
# 3. PROFESSIONAL DESIGN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f3f6fa;
}

.block-container {
    max-width: 1450px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.section-heading {
    color: #153653;
    font-size: 19px;
    font-weight: 750;
    padding: 10px 0;
    border-bottom: 2px solid #d9e4ed;
    margin: 12px 0 17px 0;
}

.stNumberInput label {
    color: #30475d !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

.stNumberInput input {
    border-radius: 7px;
    background: #ffffff;
}

.stButton > button {
    background: #174a70;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    height: 48px;
    width: 100%;
    font-size: 16px;
}

.stButton > button:hover {
    background: #236b91;
    color: white;
}

.result-card {
    background: linear-gradient(110deg, #123b5a, #1d6782);
    padding: 25px;
    border-radius: 13px;
    color: white;
    text-align: center;
    margin-top: 20px;
}

.result-card h2 {
    color: white;
    font-size: 17px;
}

.result-value {
    font-size: 43px;
    font-weight: 800;
    color: #ffd477;
}

.result-unit {
    font-size: 17px;
    color: #e5eff5;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 11px;
    padding: 22px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. YOUR UPLOADED BANNER IMAGE
# ==================================================

BANNER_PATH = BASE_DIR / "rha_concrete_banner.png"

if BANNER_PATH.exists():
    st.image(
        str(BANNER_PATH),
        use_container_width=True
    )
else:
    st.error(
        "Banner image not found. Check that "
        "rha_concrete_banner.png is in your repository."
    )


# ==================================================
# 5. APPLICATION TITLE
# ==================================================

st.markdown("""
<div style="
    background:#123b5a;
    padding:18px 25px;
    border-radius:10px;
    margin-top:15px;
    margin-bottom:20px;
">
<h2 style="color:white;margin:0;font-size:25px;">
CONCRETE COMPRESSIVE STRENGTH PREDICTION
</h2>
<p style="color:#dceaf2;margin:6px 0 0 0;font-size:14px;">
Machine Learning-Based Prediction System | Optimized XGBoost Models
</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 6. MODEL SELECTION
# ==================================================

st.markdown(
    '<div class="section-heading">01 | Prediction Model Selection</div>',
    unsafe_allow_html=True
)

model_choice = st.radio(
    "Select prediction model:",
    [
        "M1 – Conventional Mix Design",
        "M2 – Mix Design + RHA Characteristics"
    ],
    horizontal=True
)

is_m2 = model_choice.startswith("M2")

if is_m2:
    st.info(
        "M2 uses conventional concrete mix-design parameters "
        "and rice husk ash material characteristics."
    )
else:
    st.info(
        "M1 uses seven conventional concrete mix-design parameters."
    )


# ==================================================
# 7. CONCRETE MIX DESIGN INPUTS
# ==================================================

st.markdown(
    '<div class="section-heading">02 | Concrete Mix Design Parameters</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2, gap="large")

with left:

    st.markdown("**Mix Design Parameters – Part I**")

    wb = st.number_input(
        "Water-to-binder ratio (w/b)",
        min_value=0.0,
        max_value=2.0,
        value=0.40,
        step=0.01,
        format="%.2f"
    )

    opc = st.number_input(
        "Cement content (kg/m³)",
        min_value=0.0,
        value=350.0,
        step=5.0
    )

    rha = st.number_input(
        "Rice husk ash content (kg/m³)",
        min_value=0.0,
        value=50.0,
        step=5.0
    )

    coarse = st.number_input(
        "Coarse aggregate (kg/m³)",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )

with right:

    st.markdown("**Mix Design Parameters – Part II**")

    fine = st.number_input(
        "Fine aggregate (kg/m³)",
        min_value=0.0,
        value=700.0,
        step=10.0
    )

    sp = st.number_input(
        "Superplasticizer (kg/m³)",
        min_value=0.0,
        value=5.0,
        step=0.5
    )

    age = st.number_input(
        "Testing age (days)",
        min_value=1,
        value=28,
        step=1
    )


# ==================================================
# 8. RHA MATERIAL CHARACTERISTICS – M2
# ==================================================

if is_m2:

    st.markdown(
        '<div class="section-heading">03 | RHA Material Characteristics</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        cao = st.number_input(
            "Calcium oxide (CaO, %)",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.1
        )

        sio2 = st.number_input(
            "Silicon dioxide (SiO₂, %)",
            min_value=0.0,
            max_value=100.0,
            value=90.0,
            step=0.1
        )

        al2o3 = st.number_input(
            "Aluminium oxide (Al₂O₃, %)",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.1
        )

        fe2o3 = st.number_input(
            "Iron oxide (Fe₂O₃, %)",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.1
        )

    with col2:

        mgo = st.number_input(
            "Magnesium oxide (MgO, %)",
            min_value=0.0,
            max_value=100.0,
            value=0.5,
            step=0.1
        )

        loi = st.number_input(
            "Loss on ignition (LOI, %)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.1
        )

        bet = st.number_input(
            "Specific surface area (BET, m²/g)",
            min_value=0.0,
            value=20.0,
            step=1.0
        )


# ==================================================
# 9. PREDICTION
# ==================================================

st.markdown(
    '<div class="section-heading">04 | Compressive Strength Prediction</div>',
    unsafe_allow_html=True
)

st.caption(
    "Enter the experimental mix-design and material "
    "characteristics before generating a prediction."
)

if st.button("PREDICT COMPRESSIVE STRENGTH"):

    try:

        model_1, model_2 = load_models()

        if is_m2:

            features = [
                wb, opc, rha, coarse, fine, sp, age,
                cao, sio2, al2o3, fe2o3, mgo, loi, bet
            ]

            model = model_2

        else:

            features = [
                wb, opc, rha, coarse, fine, sp, age
            ]

            model = model_1

        X = np.array(
            features,
            dtype=float
        ).reshape(1, -1)

        prediction = float(model.predict(X)[0])

        st.markdown(f"""
        <div class="result-card">
            <h2>PREDICTED COMPRESSIVE STRENGTH</h2>
            <div class="result-value">{prediction:.2f}</div>
            <div class="result-unit">MPa</div>
            <p style="color:#dceaf2;font-size:12px;">
                Selected Model: {model_choice}
            </p>
        </div>
        """, unsafe_allow_html=True)

    except FileNotFoundError:
        st.error(
            "Model files not found. Check that both "
            "XGBoost model files are in the repository."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# ==================================================
# 10. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
MACHINE LEARNING FOR ADVANCED CONCRETE MATERIALS
<br>
Optimized XGBoost Prediction Framework
<br>
Compressive Strength Prediction | MPa
</div>
""", unsafe_allow_html=True)
