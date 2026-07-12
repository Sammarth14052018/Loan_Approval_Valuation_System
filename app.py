import streamlit as st
import yaml

from app.loader import load_models
from app.utils import build_applicant_from_dict
from app.predict import two_stage_predict

# --- CONFIG & INITIALIZATION ---
with open("config.yaml") as f:
    config = yaml.safe_load(f)

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")
cls, reg = load_models(config)
default = config['ui']['default_inputs']

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Model Info")
    try:
        features = list(cls.feature_names_in_)
        st.info(f"**Classifier expects {len(features)} features:**\n\n" + ", ".join(features))
    except Exception:
        st.warning("Classifier feature names unavailable")

# --- MAIN PAGE HEADER ---
st.title("🏦 Loan Approval System")
st.markdown("Enter the applicant's details below to predict approval probability and estimate loan terms.")

# --- INPUT FORM ---
# Using st.form prevents the app from rerunning on every keystroke
with st.form("applicant_form"):
    st.header("📝 Applicant Details")
    
    st.subheader("👤 Profile & Credit")
    col1, col2, col3 = st.columns(3)
    with col1:
        no_of_dependents = st.number_input("No. of Dependents", value=int(default['no_of_dependents']), min_value=0)
    with col2:
        education = st.selectbox("Education", options=["Graduate", "Not Graduate"], index=0 if default['education']=='Graduate' else 1)
    with col3:
        self_employed = st.selectbox("Self Employed", options=["Yes", "No"], index=0 if default['self_employed']=='Yes' else 1)

    st.subheader("💰 Financials & Assets")
    col4, col5 = st.columns(2)
    with col4:
        income_annum = st.number_input("Annual Income", value=float(default['income_annum']), step=50000.0)
        cibil_score = st.number_input("CIBIL Score", value=int(default['cibil_score']), min_value=300, max_value=900)
        bank_asset_value = st.number_input("Bank Assets", value=float(default['bank_asset_value']), step=10000.0)
    with col5:
        residential_assets_value = st.number_input("Residential Assets", value=float(default['residential_assets_value']), step=10000.0)
        commercial_assets_value = st.number_input("Commercial Assets", value=float(default['commercial_assets_value']), step=10000.0)
        luxury_assets_value = st.number_input("Luxury Assets", value=float(default['luxury_assets_value']), step=10000.0)

    st.subheader("📄 Loan Request")
    col6, col7 = st.columns(2)
    with col6:
        loan_amount = st.number_input("Loan Amount Requested", value=float(default['loan_amount']), step=50000.0)
    with col7:
        loan_term = st.number_input("Loan Term (Years)", value=int(default['loan_term']), min_value=1)

    # Submit button for the form
    submitted = st.form_submit_button("Run Prediction", type="primary", use_container_width=True)

# --- PREDICTION LOGIC & OUTPUT ---
if submitted:
    applicant = {
        'no_of_dependents': no_of_dependents,
        'education': education,
        'self_employed': self_employed, 
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term, 
        'cibil_score': cibil_score, 
        'residential_assets_value': residential_assets_value,
        'commercial_assets_value': commercial_assets_value, 
        'luxury_assets_value': luxury_assets_value, 
        'bank_asset_value': bank_asset_value
    }

    try:
        expected_cols = list(cls.feature_names_in_)
        applicant_df = build_applicant_from_dict(applicant, expected_cols)
        
        with st.spinner("Analyzing applicant data..."):
            results = two_stage_predict(cls, reg, applicant_df)
            res = results[0] # final dictionary 

        st.divider()
        st.header("📊 Prediction Results")

        if res['approved'] == 1:
            st.success("✅ **Application Approved**")
            
            # Using metrics for a cleaner data display
            met_col1, met_col2 = st.columns(2)
            met_col1.metric("Approval Probability", f"{res['approved_prob']:.1%}")
            met_col2.metric("Predicted Amount/Interest", f"{res['reg_pred']:,.2f}")
        else:
            st.error("❌ **Application Rejected**")
            st.metric("Approval Probability", f"{res['approved_prob']:.1%}")
            
    except Exception as e:
        st.error(f"Prediction failed: {e}")