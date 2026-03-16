"""
Streamlit UI for Loan Default Risk Prediction.

Run:
    streamlit run app/streamlit_app.py
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import requests
from PIL import Image

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Risk Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); }

    /* Cards */
    .metric-card {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        backdrop-filter: blur(6px);
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p  { margin: 0; font-size: 0.85rem; opacity: 0.75; }

    /* Risk badge */
    .risk-high {
        background: linear-gradient(135deg, #e53935, #b71c1c);
        color: white; border-radius: 10px; padding: 1.5rem;
        text-align: center; font-size: 1.8rem; font-weight: 700;
    }
    .risk-low {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        color: white; border-radius: 10px; padding: 1.5rem;
        text-align: center; font-size: 1.8rem; font-weight: 700;
    }

    /* Section headers */
    h1, h2, h3 { color: #e0f0ff !important; }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.15); }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15,32,39,0.85) !important;
        border-right: 1px solid rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_api_url() -> str:
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000").strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        base_url = f"http://{base_url}"
    return f"{base_url}/predict"


API_URL = get_api_url()
DEFAULT_USE_API = bool(os.getenv("API_BASE_URL"))

def call_api(payload: dict) -> dict | None:
    # Render free instances can cold-start slowly, so retry with a longer timeout.
    for _ in range(2):
        try:
            resp = requests.post(API_URL, json=payload, timeout=25)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            continue
    return None


def predict_locally(payload: dict) -> dict:
    """Fallback: call the predict module directly."""
    from src.models.predict import predict_default
    return predict_default(payload)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Loan Risk Predictor")
    st.markdown("---")
    st.markdown(
        "Fill in the borrower's details and click **Predict** to assess their "
        "default risk.\n\n"
        "The model is trained on historical loan data using an ensemble of "
        "machine learning algorithms."
    )
    st.markdown("---")
    use_api = st.toggle("Use REST API", value=DEFAULT_USE_API)
    st.caption(f"API endpoint: {API_URL}")
    st.markdown("---")
    st.markdown("**Model info**")
    try:
        from src.config.config import BEST_MODEL_PATH
        import joblib
        if BEST_MODEL_PATH.exists():
            model = joblib.load(BEST_MODEL_PATH)
            st.success(f"✅ {type(model).__name__}")
        else:
            st.warning("Model not trained yet.")
    except Exception:
        st.info("Run training first.")

# ── Main header ────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;'>🏦 Loan Default Risk Predictor</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;opacity:0.7;'>AI-powered credit risk assessment</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 👤 Personal Info")
    age          = st.slider("Age",                  18, 75, 35)
    income       = st.number_input("Annual Income ($)", 5000, 500000, 55000, step=1000)
    education    = st.selectbox("Education",
                    ["High School", "Bachelor's", "Master's", "PhD", "Associate"])
    marital      = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    has_dep      = st.selectbox("Has Dependents", ["No", "Yes"])

with col2:
    st.markdown("### 💼 Employment & Finance")
    emp_type     = st.selectbox("Employment Type",
                    ["Full-time", "Part-time", "Self-employed", "Unemployed"])
    months_emp   = st.slider("Months Employed", 0, 360, 36)
    has_mortgage = st.selectbox("Has Mortgage", ["No", "Yes"])
    num_lines    = st.slider("No. of Credit Lines", 0, 10, 2)
    dti          = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.3, 0.01)

with col3:
    st.markdown("### 🏷️ Loan Details")
    loan_amount  = st.number_input("Loan Amount ($)", 500, 250000, 15000, step=500)
    loan_term    = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 84, 120])
    interest     = st.slider("Interest Rate (%)", 1.0, 30.0, 8.5, 0.1)
    credit_score = st.slider("Credit Score", 300, 850, 680)
    loan_purpose = st.selectbox("Loan Purpose",
                    ["Auto", "Business", "Education", "Home", "Other"])
    has_cosigner = st.selectbox("Has Co-Signer", ["No", "Yes"])

st.markdown("---")

# ── Predict button ─────────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([3, 2, 3])
with btn_col:
    predict_btn = st.button("🔍 Predict Default Risk", use_container_width=True, type="primary")

if predict_btn:
    payload = {
        "Age":            age,
        "Income":         income,
        "LoanAmount":     loan_amount,
        "CreditScore":    credit_score,
        "MonthsEmployed": months_emp,
        "NumCreditLines": num_lines,
        "InterestRate":   interest,
        "LoanTerm":       loan_term,
        "DTIRatio":       dti,
        "Education":      education,
        "EmploymentType": emp_type,
        "MaritalStatus":  marital,
        "HasMortgage":    has_mortgage,
        "HasDependents":  has_dep,
        "LoanPurpose":    loan_purpose,
        "HasCoSigner":    has_cosigner,
    }

    with st.spinner("Analysing credit risk …"):
        if use_api:
            result = call_api(payload)
            if result is None:
                if DEFAULT_USE_API:
                    st.error("API is warming up or temporarily unavailable. Please retry in 20-30 seconds.")
                    result = None
                else:
                    st.error("API not reachable. Falling back to local model.")
                    try:
                        result = predict_locally(payload)
                    except Exception as ex:
                        st.error(f"Local model error: {ex}")
                        result = None
        else:
            try:
                result = predict_locally(payload)
            except FileNotFoundError:
                st.warning("⚠️ No trained model found. Please run `python scripts/run_training.py` first.")
                result = None
            except Exception as ex:
                st.error(f"Prediction error: {ex}")
                result = None

    if result:
        st.markdown("---")
        st.markdown("## 📊 Prediction Result")

        is_high = result["prediction"] == "High Risk"
        badge_class = "risk-high" if is_high else "risk-low"
        icon = "⚠️" if is_high else "✅"

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                f"<div class='{badge_class}'>{icon} {result['prediction']}</div>",
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f"""<div class='metric-card'>
                    <h2>{result['probability']*100:.1f}%</h2>
                    <p>Default Probability</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f"""<div class='metric-card'>
                    <h2>{result['risk_score']}</h2>
                    <p>Risk Score (0–100)</p>
                </div>""",
                unsafe_allow_html=True,
            )

        # Progress bar
        st.markdown("#### Risk Meter")
        colour = "red" if is_high else "green"
        st.progress(result["risk_score"] / 100)

        # Explanation
        with st.expander("📖 What does this mean?"):
            if is_high:
                st.error(
                    "**High Risk** — The model predicts a significant probability "
                    "of loan default based on the provided attributes. "
                    "Consider requiring additional collateral, a co-signer, or "
                    "offering a reduced loan amount."
                )
            else:
                st.success(
                    "**Low Risk** — The borrower's profile indicates a low probability "
                    "of default. Standard loan approval procedures may proceed."
                )

        # Raw JSON output
        with st.expander("🔧 Raw API Response"):
            st.json(result)

# ── Reports ────────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📈 View EDA & Model Reports"):
    reports_dir = Path(__file__).resolve().parents[1] / "reports" / "figures"
    if reports_dir.exists():
        imgs = sorted(reports_dir.glob("*.png"))
        if imgs:
            for i in range(0, len(imgs), 2):
                c1, c2 = st.columns(2)
                with c1:
                    img1 = Image.open(imgs[i])
                    st.image(img1, caption=imgs[i].stem.replace("_", " ").title(), use_column_width=True)
                if i + 1 < len(imgs):
                    with c2:
                        img2 = Image.open(imgs[i + 1])
                        st.image(img2, caption=imgs[i+1].stem.replace("_", " ").title(), use_column_width=True)
        else:
            st.info("No plots found. Run the training pipeline first.")
    else:
        st.info("Reports directory not found. Run `python scripts/run_training.py` to generate.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<hr><p style='text-align:center;opacity:0.5;font-size:0.8rem;'>"
    "Loan Default Risk Predictor · Built with Streamlit & scikit-learn"
    "</p>",
    unsafe_allow_html=True,
)
