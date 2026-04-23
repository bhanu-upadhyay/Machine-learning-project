import streamlit as st
import numpy as np
import pickle
import pandas as pd
import os

# ─────────────────────────────────────────────
#  Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Real transaction presets (from Kaggle dataset)
# ─────────────────────────────────────────────
PRESETS = {
    "🚨 Fraud Sample 1  ($0.00)": {
        "time": 406.0, "amount": 0.0,
        "v": [-2.312227, 1.951992, -1.609851, 3.997906, -0.522188, -1.426545,
              -2.537387, 1.391657, -2.770089, -2.772272, 3.202033, -2.899907,
              -0.595222, -4.289254, 0.389724, -1.140747, -2.830056, -0.016822,
               0.416956, 0.126911, 0.517232, -0.035049, -0.465211, 0.320198,
               0.044519, 0.177840, 0.261145, -0.143276],
    },
    "🚨 Fraud Sample 2  ($529.00)": {
        "time": 472.0, "amount": 529.0,
        "v": [-3.043541, -3.157307, 1.088463, 2.288644, 1.359805, -1.064823,
               0.325574, -0.067794, -0.270953, -0.838587, -0.414575, -0.503141,
               0.676502, -1.692029, 2.000635, 0.667780, 0.599717, 1.725321,
               0.283345, 2.102339, 0.661696, 0.435477, 1.375966, -0.293803,
               0.279798, -0.145362, -0.252773, 0.035764],
    },
    "🚨 Fraud Sample 3  ($239.93)": {
        "time": 4462.0, "amount": 239.93,
        "v": [-2.303350, 1.759247, -0.359745, 2.330243, -0.821628, -0.075788,
               0.562320, -0.399147, -0.238253, -1.525412, 2.032912, -6.560124,
               0.022937, -1.470102, -0.698826, -2.282194, -4.781831, -2.615665,
              -1.334441, -0.430022, -0.294166, -0.932391, 0.172726, -0.087330,
              -0.156114, -0.542628, 0.039566, -0.153029],
    },
    "✅ Legit Sample 1  ($149.62)": {
        "time": 0.0, "amount": 149.62,
        "v": [-1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 0.462388,
               0.239599, 0.098698, 0.363787, 0.090794, -0.551600, -0.617801,
              -0.991390, -0.311169, 1.468177, -0.470401, 0.207971, 0.025791,
               0.403993, 0.251412, -0.018307, 0.277838, -0.110474, 0.066928,
               0.128539, -0.189115, 0.133558, -0.021053],
    },
    "✅ Legit Sample 2  ($2.69)": {
        "time": 0.0, "amount": 2.69,
        "v": [1.191857, 0.266151, 0.166480, 0.448154, 0.060018, -0.082361,
             -0.078803, 0.085102, -0.255425, -0.166974, 1.612727, 1.065235,
              0.489095, -0.143772, 0.635558, 0.463917, -0.114805, -0.183361,
             -0.145783, -0.069083, -0.225775, -0.638672, 0.101288, -0.339846,
              0.167170, 0.125895, -0.008983, 0.014724],
    },
    "✅ Legit Sample 3  ($378.66)": {
        "time": 1.0, "amount": 378.66,
        "v": [-1.358354, -1.340163, 1.773209, 0.379780, -0.503198, 1.800499,
               0.791461, 0.247676, -1.514654, 0.207643, 0.624501, 0.066084,
               0.717293, -0.165946, 2.345865, -2.890083, 1.109969, -0.121359,
              -2.261857, 0.524980, 0.247998, 0.771679, 0.909412, -0.689281,
              -0.327642, -0.139097, -0.055353, -0.059752],
    },
}

# ─────────────────────────────────────────────
#  Session-state defaults
# ─────────────────────────────────────────────
if "time_val" not in st.session_state:
    st.session_state["time_val"] = 50000.0
if "amount" not in st.session_state:
    st.session_state["amount"] = 120.50
if "v_vals" not in st.session_state:
    st.session_state["v_vals"] = [0.0] * 28
if "preset_label" not in st.session_state:
    st.session_state["preset_label"] = None

# ── KEY FIX: sync session state into widget keys before any widget renders ──
st.session_state["time_input"]   = float(st.session_state["time_val"])
st.session_state["amount_input"] = float(st.session_state["amount"])

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e0e0e0;
    }
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.05);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid rgba(99,179,237,0.3);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .hero h1 { font-size: 2.2rem; font-weight: 800; color: #63b3ed; margin: 0 0 .5rem; }
    .hero p  { color: #a0aec0; font-size: 1rem; margin: 0; line-height: 1.6; }
    .card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(10px);
    }
    .card-title {
        font-size: 1rem; font-weight: 700; color: #63b3ed;
        text-transform: uppercase; letter-spacing: .08em;
        margin-bottom: 1rem; display: flex; align-items: center; gap: .5rem;
    }
    .result-fraud {
        background: linear-gradient(135deg, rgba(229,62,62,.25), rgba(197,48,48,.15));
        border: 2px solid #fc8181; border-radius: 14px;
        padding: 1.8rem; text-align: center; animation: pulse 2s infinite;
    }
    .result-legit {
        background: linear-gradient(135deg, rgba(72,187,120,.25), rgba(47,133,90,.15));
        border: 2px solid #68d391; border-radius: 14px;
        padding: 1.8rem; text-align: center;
    }
    .result-title { font-size: 1.6rem; font-weight: 800; margin-bottom: .4rem; }
    .result-sub   { font-size: .95rem; opacity: .8; }
    .badge {
        display: inline-block;
        background: rgba(99,179,237,.2); border: 1px solid rgba(99,179,237,.4);
        color: #90cdf4; border-radius: 20px;
        padding: .2rem .75rem; font-size: .78rem; font-weight: 600; margin: .2rem .15rem;
    }
    .model-badge {
        display: inline-block;
        background: rgba(154,117,234,.2); border: 1px solid rgba(154,117,234,.4);
        color: #d6bcfa; border-radius: 8px;
        padding: .25rem .7rem; font-size: .82rem; margin: .2rem .2rem;
    }
    .metric-box {
        background: rgba(255,255,255,0.06); border-radius: 10px;
        padding: .9rem 1rem; text-align: center; border: 1px solid rgba(255,255,255,0.1);
    }
    .metric-val { font-size: 1.5rem; font-weight: 800; color: #63b3ed; }
    .metric-lbl { font-size: .75rem; color: #a0aec0; text-transform: uppercase; letter-spacing: .06em; }
    .preset-tag {
        display: inline-block;
        background: rgba(99,179,237,.15); border: 1px solid rgba(99,179,237,.3);
        color: #90cdf4; border-radius: 8px;
        padding: .3rem .8rem; font-size: .82rem; margin-bottom: .8rem;
    }
    .divider { border: none; border-top: 1px solid rgba(255,255,255,.08); margin: 1.2rem 0; }
    .footer {
        text-align: center; padding: 1.5rem 0 .5rem;
        color: #718096; font-size: .82rem;
        border-top: 1px solid rgba(255,255,255,.06); margin-top: 2rem;
    }
    .footer span { color: #63b3ed; font-weight: 600; }
    @keyframes pulse {
        0%,100% { box-shadow: 0 0 0 0 rgba(252,129,129,.4); }
        50%      { box-shadow: 0 0 0 12px rgba(252,129,129,0); }
    }
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stFileUploader"] label { color: #a0aec0 !important; font-size:.9rem; }
    div[data-testid="stButton"] button {
        background: linear-gradient(135deg,#3182ce,#2b6cb0);
        color: white; border: none; border-radius: 10px;
        padding: .6rem 2rem; font-weight: 700; font-size: 1rem;
        width: 100%; transition: all .2s;
    }
    div[data-testid="stButton"] button:hover {
        background: linear-gradient(135deg,#4299e1,#3182ce);
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(66,153,225,.4);
    }
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_scaler(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_feature_vector(time_val: float, amount: float, v_vals: list) -> np.ndarray:
    # Feature order matches training: Time, V1–V28, Amount
    return np.array([[time_val] + v_vals + [amount]])


def predict_single(model, features: np.ndarray):
    pred  = model.predict(features)[0]
    proba = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None
    return int(pred), proba


def predict_csv(model, scaler, df: pd.DataFrame) -> pd.DataFrame:
    required = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return pd.DataFrame()
    X        = df[required].values
    X_scaled = scaler.transform(X)
    preds    = model.predict(X_scaled)
    df       = df.copy()
    df["Prediction"] = ["🚨 Fraud" if p == 1 else "✅ Legit" for p in preds]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[:, 1]
        df["Fraud Probability (%)"] = (proba * 100).round(2)
    return df


# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Project Info")
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-bottom:1rem;'>
        <div style='color:#a0aec0;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.3rem;'>Domain</div>
        <span class='badge'>💳 Finance</span>
    </div>
    <div style='margin-bottom:1rem;'>
        <div style='color:#a0aec0;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.3rem;'>Task Type</div>
        <span class='badge'>🎯 Binary Classification</span>
    </div>
    <div style='margin-bottom:1rem;'>
        <div style='color:#a0aec0;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.3rem;'>Dataset Features</div>
        <span class='badge'>30 Features (V1–V28, Time, Amount)</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**🤖 Models Used**")
    for m in ["Logistic Regression", "SVM", "Decision Tree", "Random Forest"]:
        st.markdown(f"<span class='model-badge'>{m}</span>", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("**📌 How it works**")
    st.markdown("""
    <div style='color:#a0aec0;font-size:.85rem;line-height:1.7;'>
    1. Enter transaction details (or load a preset)<br>
    2. Click <b style='color:#63b3ed;'>Predict</b><br>
    3. View fraud / legit result<br><br>
    Or upload a CSV for batch predictions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    model_path  = st.text_input("📂 Model path",  value="model.pkl",  help="Path to your trained .pkl model")
    scaler_path = st.text_input("📂 Scaler path", value="scaler.pkl", help="Path to your fitted scaler")
    st.caption("V1–V28 are PCA-anonymised features from the original Kaggle dataset.")


# ─────────────────────────────────────────────
#  Hero header
# ─────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🛡️ Credit Card Fraud Detection System</h1>
    <p>
        An AI-powered system that analyses transaction patterns to detect fraudulent activity in real time.
        Enter transaction details below — or load a real sample from the Kaggle dataset — and get an
        instant prediction powered by machine learning.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Quick-stat row
# ─────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
for col, val, lbl in [
    (c1, "284,807", "Total Transactions"),
    (c2, "492",     "Fraudulent Cases"),
    (c3, "0.17 %",  "Fraud Rate"),
    (c4, "30",      "Input Features"),
]:
    col.markdown(f"""
    <div class='metric-box'>
        <div class='metric-val'>{val}</div>
        <div class='metric-lbl'>{lbl}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Tabs
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍  Single Transaction", "📂  Batch CSV Upload"])

# ══════════════════════════════════════════════
#  TAB 1 – single prediction
# ══════════════════════════════════════════════
with tab1:
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Preset loader ────────────────────────────────────────────────────────
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>⚡ Quick Load — Real Dataset Samples</div>", unsafe_allow_html=True)
    st.caption("These are actual transactions extracted from the Kaggle Credit Card Fraud dataset.")

    preset_cols  = st.columns(3)
    preset_names = list(PRESETS.keys())

    for idx, name in enumerate(preset_names):
        if preset_cols[idx % 3].button(name, key=f"preset_{idx}"):
            p = PRESETS[name]
            st.session_state["time_val"]     = p["time"]
            st.session_state["amount"]       = p["amount"]
            st.session_state["v_vals"]       = p["v"].copy()
            st.session_state["preset_label"] = name
            st.rerun()

    if st.session_state["preset_label"]:
        st.markdown(
            f"<div class='preset-tag'>📌 Loaded: {st.session_state['preset_label']}</div>",
            unsafe_allow_html=True,
        )

    if st.button("🔄 Reset to Defaults", key="reset_btn"):
        st.session_state["time_val"]     = 50000.0
        st.session_state["amount"]       = 120.50
        st.session_state["v_vals"]       = [0.0] * 28
        st.session_state["preset_label"] = None
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Two-column layout ────────────────────────────────────────────────────
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>💳 Transaction Details</div>", unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            time_val = st.number_input(
                "⏱️ Transaction Time (s)",
                min_value=0.0,
                max_value=200000.0,
                step=1000.0,
                help="Seconds elapsed since first transaction in dataset",
                key="time_input",
            )
        with col_b:
            amount = st.number_input(
                "💰 Transaction Amount ($)",
                min_value=0.0,
                max_value=50000.0,
                step=0.01,
                help="Transaction amount in USD",
                key="amount_input",
            )

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        risk_score = st.slider(
            "⚠️ Perceived Risk Level (UI only)",
            min_value=0, max_value=100, value=30,
            help="Your manual risk estimate — not fed to the model",
        )
        risk_color = "#68d391" if risk_score < 40 else "#f6ad55" if risk_score < 70 else "#fc8181"
        st.markdown(f"""
        <div style='background:rgba(255,255,255,.06);border-radius:8px;padding:.6rem 1rem;
                    display:flex;align-items:center;gap:.8rem;'>
            <div style='flex:1;background:rgba(255,255,255,.1);border-radius:20px;height:8px;'>
                <div style='width:{risk_score}%;background:{risk_color};border-radius:20px;height:8px;
                            transition:width .4s;'></div>
            </div>
            <span style='color:{risk_color};font-weight:700;min-width:40px;'>{risk_score}%</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # ── V1–V28 Advanced Input ────────────────────────────────────────────
        with st.expander("🔧 Advanced — V1–V28 PCA Features (optional)"):
            st.caption("Leave as 0 if unknown. These are PCA-anonymised components from the original dataset.")

            v_input_str = st.text_area(
                "📋 Paste V1–V28 values (comma-separated)",
                placeholder="Example: -1.35, -0.07, 2.53, 1.37, -0.33, 0.46, ...",
                key="v_paste_input",
            )

            # Start from session state (preset values flow through here)
            v_vals = st.session_state["v_vals"].copy()

            # Override with pasted values if provided
            if v_input_str.strip():
                try:
                    raw_values = [x.strip() for x in v_input_str.split(",") if x.strip()]
                    parsed     = [float(x) for x in raw_values]

                    if len(parsed) < 28:
                        st.warning(
                            f"⚠️ Only {len(parsed)} values provided. "
                            f"Remaining {28 - len(parsed)} filled with 0."
                        )
                    elif len(parsed) > 28:
                        st.info(f"ℹ️ {len(parsed)} values found — only first 28 will be used.")

                    for i in range(min(len(parsed), 28)):
                        v_vals[i] = parsed[i]

                    st.success(f"✅ {min(len(parsed), 28)} values loaded successfully!")

                except ValueError as e:
                    st.error(f"❌ Invalid format! Use comma-separated numbers only. ({e})")

            st.markdown("<hr class='divider'>", unsafe_allow_html=True)

            # Single loop — 28 number_input fields with unique keys
            v_cols = st.columns(4)
            for i in range(28):
                v_vals[i] = v_cols[i % 4].number_input(
                    label=f"V{i + 1}",
                    value=float(v_vals[i]),
                    format="%.4f",
                    key=f"v_input_{i + 1}",
                )

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Result card ──────────────────────────────────────────────────────────
    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>🧠 Prediction Result</div>", unsafe_allow_html=True)

        predict_btn = st.button("🔍  Predict Transaction", key="predict_single")

        if predict_btn:
            model_missing  = not os.path.exists(model_path)
            scaler_missing = not os.path.exists(scaler_path)

            if model_missing or scaler_missing:
                if model_missing:
                    st.error(
                        f"❌ Model file **{model_path}** not found.\n\n"
                        "Run `python train_model.py` to generate it."
                    )
                if scaler_missing:
                    st.error(
                        f"❌ Scaler file **{scaler_path}** not found.\n\n"
                        "Run `python train_model.py` to generate it."
                    )
            else:
                with st.spinner("Analysing transaction…"):
                    try:
                        mdl    = load_model(model_path)
                        scaler = load_scaler(scaler_path)

                        features        = build_feature_vector(time_val, amount, v_vals)
                        features_scaled = scaler.transform(features)
                        pred, proba     = predict_single(mdl, features_scaled)

                        if pred == 1:
                            st.markdown("""
                            <div class='result-fraud'>
                                <div style='font-size:3rem;'>🚨</div>
                                <div class='result-title' style='color:#fc8181;'>FRAUDULENT</div>
                                <div class='result-sub'>This transaction has been flagged as potentially fraudulent.</div>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class='result-legit'>
                                <div style='font-size:3rem;'>✅</div>
                                <div class='result-title' style='color:#68d391;'>LEGITIMATE</div>
                                <div class='result-sub'>This transaction appears to be genuine and safe.</div>
                            </div>
                            """, unsafe_allow_html=True)

                        if proba is not None:
                            fraud_pct = proba[1] * 100 if len(proba) > 1 else proba[0] * 100
                            legit_pct = 100 - fraud_pct
                            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
                            st.markdown("**📊 Confidence Breakdown**")
                            p1, p2 = st.columns(2)
                            p1.metric("✅ Legit", f"{legit_pct:.1f}%")
                            p2.metric("🚨 Fraud", f"{fraud_pct:.1f}%")

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
        else:
            st.markdown("""
            <div style='text-align:center;padding:2.5rem 1rem;color:#4a5568;'>
                <div style='font-size:3rem;margin-bottom:1rem;'>🔍</div>
                <div style='font-size:1rem;'>Fill in the transaction details<br>and click <b>Predict</b> to get a result.</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Input summary ────────────────────────────────────────────────────
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>📋 Input Summary</div>", unsafe_allow_html=True)
        s1, s2 = st.columns(2)
        s1.markdown(f"**Time:** `{time_val:,.0f} s`")
        s2.markdown(f"**Amount:** `${amount:,.2f}`")
        non_zero = sum(1 for v in v_vals if v != 0.0)
        st.caption(f"V-features provided: {non_zero}/28 non-zero values")
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 2 – batch CSV upload
# ══════════════════════════════════════════════
with tab2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>📂 Batch Prediction — Upload CSV</div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:rgba(99,179,237,.08);border:1px solid rgba(99,179,237,.2);border-radius:10px;
                padding:1rem 1.2rem;margin-bottom:1rem;color:#a0aec0;font-size:.88rem;line-height:1.7;'>
        📌 <b>Required columns:</b>
        <code>Time</code>, <code>V1</code> … <code>V28</code>, <code>Amount</code><br>
        An optional <code>Class</code> column (0 / 1) can be included for ground-truth accuracy comparison.<br>
        Column order should match the training data feature order.
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded **{len(df_raw):,}** rows × **{len(df_raw.columns)}** columns")

            with st.expander("👀 Preview raw data (first 10 rows)"):
                st.dataframe(df_raw.head(10), use_container_width=True)

            model_missing  = not os.path.exists(model_path)
            scaler_missing = not os.path.exists(scaler_path)

            if model_missing or scaler_missing:
                if model_missing:
                    st.error(f"❌ Model file **{model_path}** not found.")
                if scaler_missing:
                    st.error(f"❌ Scaler file **{scaler_path}** not found.")
            else:
                if st.button("🚀  Run Batch Prediction", key="predict_batch"):
                    with st.spinner("Running predictions on all rows…"):
                        try:
                            mdl    = load_model(model_path)
                            scaler = load_scaler(scaler_path)

                            df_results = predict_csv(mdl, scaler, df_raw)

                            if not df_results.empty:
                                total       = len(df_results)
                                fraud_count = (df_results["Prediction"] == "🚨 Fraud").sum()
                                legit_count = total - fraud_count

                                rc1, rc2, rc3 = st.columns(3)
                                rc1.metric("📊 Total",      f"{total:,}")
                                rc2.metric("🚨 Fraudulent", f"{fraud_count:,}",
                                           delta=f"{fraud_count/total*100:.2f}%",
                                           delta_color="inverse")
                                rc3.metric("✅ Legitimate", f"{legit_count:,}")

                                # Ground-truth comparison (if Class column present)
                                if "Class" in df_results.columns:
                                    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
                                    st.markdown("**🎯 Ground-Truth Comparison** *(Class column detected)*")
                                    pred_binary = (df_results["Prediction"] == "🚨 Fraud").astype(int)
                                    correct     = (pred_binary == df_results["Class"]).sum()
                                    accuracy    = correct / total * 100
                                    gc1, gc2 = st.columns(2)
                                    gc1.metric("✔️ Correct Predictions", f"{correct:,}")
                                    gc2.metric("🎯 Accuracy",            f"{accuracy:.1f}%")

                                st.markdown("<hr class='divider'>", unsafe_allow_html=True)
                                st.markdown("**📋 Results Table**")

                                def highlight_fraud(row):
                                    color = (
                                        "background-color: rgba(229,62,62,.15);"
                                        if "Fraud" in str(row.get("Prediction", ""))
                                        else ""
                                    )
                                    return [color] * len(row)

                                st.dataframe(
                                    df_results.style.apply(highlight_fraud, axis=1),
                                    use_container_width=True,
                                )

                                csv_out = df_results.to_csv(index=False).encode("utf-8")
                                st.download_button(
                                    "⬇️  Download Results CSV",
                                    data=csv_out,
                                    file_name="fraud_predictions.csv",
                                    mime="text/csv",
                                )
                        except Exception as e:
                            st.error(f"Batch prediction failed: {e}")
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
    else:
        st.markdown("""
        <div style='text-align:center;padding:3rem 1rem;color:#4a5568;'>
            <div style='font-size:3.5rem;margin-bottom:1rem;'>📂</div>
            <div style='font-size:1rem;'>Upload a CSV file to run batch predictions<br>across multiple transactions at once.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    🛡️ Credit Card Fraud Detection System &nbsp;|&nbsp;
    Built with ❤️ using <span>Streamlit</span> &nbsp;|&nbsp;
    Made by <span>Your Name</span>
    <br><br>
    <span style='font-size:.75rem;color:#4a5568;'>
        Dataset: Kaggle Credit Card Fraud Detection &nbsp;·&nbsp;
        Features: Time, V1–V28 (PCA), Amount
    </span>
</div>
""", unsafe_allow_html=True)