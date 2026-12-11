import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import matplotlib.pyplot as plt
import shap

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.preprocessing import preprocess_data
from utils.dose_logic import format_dose_recommendation, check_safety_limits

def safe_rerun():
    if hasattr(st, 'rerun'):
        st.rerun()
    elif hasattr(st, 'experimental_rerun'):
        st.experimental_rerun()


# Page Config
st.set_page_config(
    page_title="Drug Dosage Prediction System", 
    layout="wide", 
    page_icon="💊",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stApp header {
        background-color: #ffffff;
        border-bottom: 1px solid #e0e0e0;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e0e0e0;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
    }
    .metric-label {
        font-size: 1rem;
        color: #6b7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .risk-high {
        color: #dc2626;
        background-color: #fee2e2;
        padding: 8px 16px;
        border-radius: 9999px;
        font-weight: 600;
        display: inline-block;
    }
    .risk-low {
        color: #059669;
        background-color: #d1fae5;
        padding: 8px 16px;
        border-radius: 9999px;
        font-weight: 600;
        display: inline-block;
    }
    h1, h2, h3 {
        color: #111827;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        font-weight: 600;
    }
    .dose-card {
        background-color: #eff6ff;
        border-left: 5px solid #3b82f6;
        padding: 20px;
        border-radius: 8px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource
def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'models')
    
    dose_model = joblib.load(os.path.join(model_dir, 'dose_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    imputer = joblib.load(os.path.join(model_dir, 'imputer.pkl'))
    
    return dose_model, scaler, imputer

try:
    dose_model, scaler, imputer = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# --- Sidebar ---
st.sidebar.title("💊 Patient Data Input")

# Initialize Session State for Inputs if not present
default_inputs = {
    'age': 65, 'sex': 'M', 'hypertension': False, 'diabetes': False, 'ckd': False,
    'heart_rate': 85, 'systolic_bp': 110, 'resp_rate': 20, 'spo2': 95, 'temp_c': 37.0,
    'wbc': 10.0, 'lactate': 1.5, 'sofa': 2
}

for key, val in default_inputs.items():
    if key not in st.session_state:
        st.session_state[key] = val

def load_example(case_type):
    if case_type == "Healthy":
        updates = {
            'age': 45, 'sex': 'F', 'hypertension': False, 'diabetes': False, 'ckd': False,
            'heart_rate': 72, 'systolic_bp': 120, 'resp_rate': 16, 'spo2': 99, 'temp_c': 36.8,
            'wbc': 6.5, 'lactate': 0.8, 'sofa': 0
        }
    elif case_type == "Critical":
        updates = {
            'age': 78, 'sex': 'M', 'hypertension': True, 'diabetes': True, 'ckd': False,
            'heart_rate': 115, 'systolic_bp': 90, 'resp_rate': 28, 'spo2': 91, 'temp_c': 38.9,
            'wbc': 18.5, 'lactate': 4.2, 'sofa': 8
        }
    
    for k, v in updates.items():
        st.session_state[k] = v

st.sidebar.markdown("### ⚡ Quick Load Examples")
col_ex1, col_ex2 = st.sidebar.columns(2)
if col_ex1.button("🟢 Stable"):
    load_example("Healthy")
    safe_rerun()
if col_ex2.button("🔴 Critical"):
    load_example("Critical")
    safe_rerun()

st.sidebar.markdown("---")

# Input Widgets (Real-time, no form)
# We use 'key' to bind to session state.
age = st.sidebar.number_input("Age", 18, 100, key='age')
sex = st.sidebar.selectbox("Sex", ["M", "F"], index=0 if st.session_state.sex == 'M' else 1, key='sex_input') 
# Note: Selectbox key needs to be handled carefully if we want to update it programmatically via index. 
# Easier to just map 'sex' state to index or use key='sex' and pass index based on state?
# Streamlit selectbox takes 'index'. If we update state 'sex', we need to update index?
# Actually, if we use key='sex', Streamlit handles it? 
# Let's use a callback or just simple logic. 
# For selectbox, if we change session_state['sex'], the widget updates?
# Yes, if we use key='sex'. But selectbox value is the string.
# So let's use key='sex'.

st.sidebar.markdown("#### Comorbidities")
col_c1, col_c2, col_c3 = st.sidebar.columns(3)
hypertension = col_c1.checkbox("HTN", key='hypertension')
diabetes = col_c2.checkbox("DM", key='diabetes')
ckd = col_c3.checkbox("CKD", key='ckd')

st.sidebar.markdown("#### Vitals")
heart_rate = st.sidebar.slider("Heart Rate (bpm)", 40, 200, key='heart_rate')
systolic_bp = st.sidebar.slider("Systolic BP (mmHg)", 50, 250, key='systolic_bp')
resp_rate = st.sidebar.slider("Respiratory Rate (bpm)", 10, 60, key='resp_rate')
spo2 = st.sidebar.slider("SpO2 (%)", 50, 100, key='spo2')
temp_c = st.sidebar.slider("Temperature (°C)", 35.0, 42.0, key='temp_c')

st.sidebar.markdown("#### Labs & Scores")
wbc = st.sidebar.number_input("WBC Count (K/uL)", 0.0, 50.0, key='wbc')
lactate = st.sidebar.number_input("Lactate (mmol/L)", 0.0, 20.0, key='lactate')
sofa = st.sidebar.slider("SOFA Score", 0, 24, key='sofa')

# Create DataFrame from session state (or widgets directly)
data = {
    'age': st.session_state.age,
    'sex': st.session_state.get('sex', 'M'), # Fallback if key issue
    'comorb_hypertension': 1 if st.session_state.hypertension else 0,
    'comorb_diabetes': 1 if st.session_state.diabetes else 0,
    'comorb_ckd': 1 if st.session_state.ckd else 0,
    'heart_rate': st.session_state.heart_rate,
    'systolic_bp': st.session_state.systolic_bp,
    'resp_rate': st.session_state.resp_rate,
    'spo2': st.session_state.spo2,
    'temp_c': st.session_state.temp_c,
    'wbc': st.session_state.wbc,
    'lactate': st.session_state.lactate,
    'sofa_est': st.session_state.sofa
}
input_df = pd.DataFrame(data, index=[0])

# --- Main Content ---
st.title("💊 Drug Dosage Prediction System")
st.markdown("AI-powered drug dosage recommendation based on patient vitals and clinical data.")

# Manual Analyze Button (Optional, but good for UX if user wants to feel in control)
# Since we are real-time, this button just reruns (which is a no-op effectively, but gives feedback)
if st.sidebar.button("🔄 Predict Dosages", type="primary"):
    safe_rerun()

# Preprocessing
feature_cols = [
    'age', 'comorb_hypertension', 'comorb_diabetes', 'comorb_ckd',
    'heart_rate', 'systolic_bp', 'resp_rate', 'spo2', 'temp_c',
    'wbc', 'lactate', 'sofa_est'
]
X_input = input_df[feature_cols].copy()

try:
    X_scaled = pd.DataFrame(imputer.transform(X_input), columns=feature_cols)
    X_scaled = pd.DataFrame(scaler.transform(X_scaled), columns=feature_cols)
except Exception as e:
    st.error(f"Preprocessing Error: {e}")
    st.stop()

# Predictions - Direct to Dosage
dose_preds = dose_model.predict(X_scaled)[0]

# Calculate severity based on vitals and SOFA score
severity_score = 0
if sofa >= 6:
    severity_score += 3
elif sofa >= 2:
    severity_score += 1

if systolic_bp < 90:
    severity_score += 2
if lactate > 2.0:
    severity_score += 2
if heart_rate > 100:
    severity_score += 1

severity_level = "Critical" if severity_score >= 5 else "Moderate" if severity_score >= 2 else "Stable"
severity_color = "#dc2626" if severity_level == "Critical" else "#f59e0b" if severity_level == "Moderate" else "#059669"

# --- Dashboard Layout ---
col_main1, col_main2 = st.columns([2, 1])

with col_main1:
    st.markdown("### 📊 Patient Assessment")
    
    # Assessment Cards
    assess_col1, assess_col2, assess_col3 = st.columns(3)
    
    with assess_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Severity Level</div>
                <div style="margin-top: 10px;"><span class="risk-{'high' if severity_level == 'Critical' else 'low'}" style="background-color: {severity_color}33; color: {severity_color};">{severity_level.upper()}</span></div>
            </div>
            """, unsafe_allow_html=True
        )
        
    with assess_col2:
        sofa_color_display = "#dc2626" if sofa >= 6 else "#f59e0b" if sofa >= 2 else "#059669"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">SOFA Score</div>
                <div class="metric-value" style="color: {sofa_color_display};">{sofa}</div>
            </div>
            """, unsafe_allow_html=True
        )
        
    with assess_col3:
        map_estimate = systolic_bp - 10  # Rough MAP estimate
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">MAP (est.)</div>
                <div class="metric-value" style="font-size: 2rem; color: {'#dc2626' if map_estimate < 65 else '#059669'};">{map_estimate}</div>
            </div>
            """, unsafe_allow_html=True
        )

    # Dose Recommendation Section - Always Show
    st.markdown("### 💊 Predicted Drug Dosages")
    st.info("AI-predicted dosages based on patient vitals, labs, and clinical severity.")
    
    treatment_plan = format_dose_recommendation(dose_preds)
    patient_data = {
        'age': age,
        'ckd': ckd,
        'lactate': lactate
    }
    warnings = check_safety_limits(treatment_plan, patient_data)
    
    col_hemo1, col_hemo2 = st.columns(2)
    
    with col_hemo1:
        norepi = treatment_plan["hemodynamic"]["norepinephrine"]
        st.markdown(
            f"""
            <div class="dose-card">
                <h5 style="margin-top:0; color:#1e40af;">Norepinephrine (Vasopressor)</h5>
                <div style="font-size: 1.8em; font-weight: bold; color: #111827;">{norepi['dose']}</div>
                <div style="font-size: 0.9em; color: #4b5563;">Target Range: {norepi['range']}</div>
                <div style="font-size: 0.85em; color: #6b7280; margin-top: 8px; font-style: italic;">{norepi['instruction']}</div>
            </div>
            """, unsafe_allow_html=True
        )
        
    with col_hemo2:
        fluids = treatment_plan["hemodynamic"]["fluids"]
        st.markdown(
            f"""
            <div class="dose-card" style="border-left-color: #10b981; background-color: #ecfdf5;">
                <h5 style="margin-top:0; color:#047857;">IV Fluids (Crystalloid)</h5>
                <div style="font-size: 1.8em; font-weight: bold; color: #111827;">{fluids['dose']}</div>
                <div style="font-size: 0.9em; color: #4b5563;">Range: {fluids['range']}</div>
                <div style="font-size: 0.85em; color: #6b7280; margin-top: 8px; font-style: italic;">{fluids['instruction']}</div>
            </div>
            """, unsafe_allow_html=True
        )
        
    if warnings:
        st.markdown("#### ⚠️ Safety Warnings")
        for w in warnings:
            st.warning(f"⚠️ {w}")

    # SHAP Explanation for Dose Model
    st.markdown("### 🧠 Dosage Prediction Interpretation")
    with st.expander("View Feature Importance (SHAP)", expanded=False):
        try:
            st.caption("Understanding which patient factors most influence the predicted drug dosages.")
            # Note: SHAP for MultiOutputRegressor is more complex
            # We'll show a simplified version or feature importances
            if hasattr(dose_model, 'estimators_'):
                # MultiOutputRegressor - get first estimator (vasopressor)
                base_estimator = dose_model.estimators_[0]
                if hasattr(base_estimator, 'feature_importances_'):
                    importances = base_estimator.feature_importances_
                    feature_importance_df = pd.DataFrame({
                        'Feature': feature_cols,
                        'Importance': importances
                    }).sort_values('Importance', ascending=False)
                    
                    st.markdown("**Feature Importance for Vasopressor Dosage:**")
                    st.bar_chart(feature_importance_df.set_index('Feature'))
            else:
                st.info("SHAP explanation not available for this model type.")
        except Exception as e:
            st.warning(f"Could not generate explanation: {e}")

with col_main2:
    st.markdown("### 📋 Patient Summary")
    st.table(input_df.astype(str).T)
    
    st.markdown("### ℹ️ Clinical Guidelines")
    st.info("""
    **Dosage Considerations:**
    - Vasopressors: Titrate to maintain MAP ≥ 65 mmHg.
    - IV Fluids: Monitor for fluid overload (lung sounds, edema).
    - Adjust for renal function (CKD patients).
    - Consider patient weight and comorbidities.
    
    **Safety Monitoring:**
    - Continuous vital signs monitoring required.
    - Reassess every 15-30 minutes during titration.
    - Watch for adverse effects (arrhythmias, ischemia).
    """)

