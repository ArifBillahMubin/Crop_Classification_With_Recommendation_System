import streamlit as st
import pickle
import numpy as np
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="centered",
)

# ── Crop mapping ───────────────────────────────────────────────────────────────
crop_dict = {
    1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut",
    6: "Papaya", 7: "Orange", 8: "Apple", 9: "Muskmelon", 10: "Watermelon",
    11: "Grapes", 12: "Mango", 13: "Banana", 14: "Pomegranate", 15: "Lentil",
    16: "Blackgram", 17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
    20: "Kidneybeans", 21: "Chickpea", 22: "Coffee",
}

# ── Load model & scaler ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    errors = []
    model, scaler = None, None

    for fname, label in [("model.pkl", "model"), ("minmaxscaler.pkl", "scaler")]:
        if not os.path.exists(fname):
            errors.append(f"❌ `{fname}` not found. Make sure it is in the same folder as `app.py`.")

    if errors:
        return None, None, errors

    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        errors.append(f"❌ Failed to load `model.pkl`: {e}")

    try:
        with open("minmaxscaler.pkl", "rb") as f:
            scaler = pickle.load(f)
    except Exception as e:
        errors.append(f"❌ Failed to load `minmaxscaler.pkl`: {e}")

    return model, scaler, errors


model, scaler, load_errors = load_artifacts()

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #555;
        margin-bottom: 2rem;
        font-size: 1rem;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1B5E20;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #A5D6A7;
        padding-bottom: 4px;
    }
    .result-box {
        background: linear-gradient(135deg, #E8F5E9, #C8E6C9);
        border-left: 6px solid #2E7D32;
        border-radius: 10px;
        padding: 1.2rem 1.6rem;
        margin-top: 1.5rem;
    }
    .result-crop {
        font-size: 2rem;
        font-weight: 800;
        color: #1B5E20;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🌾 Crop Recommendation System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Enter your soil and weather conditions below to discover '
    'the most suitable crop for your field.</p>',
    unsafe_allow_html=True,
)

# ── Show load errors if any ────────────────────────────────────────────────────
if load_errors:
    for err in load_errors:
        st.error(err)
    st.stop()

# ── Input form ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header">🧪 Soil Nutrients</p>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0,
                        help="Ratio of Nitrogen content in soil (kg/ha)")
with col2:
    P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0,
                        help="Ratio of Phosphorus content in soil (kg/ha)")
with col3:
    K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0, step=1.0,
                        help="Ratio of Potassium content in soil (kg/ha)")

st.markdown('<p class="section-header">🌤️ Weather & Soil Conditions</p>', unsafe_allow_html=True)
col4, col5, col6, col7 = st.columns(4)
with col4:
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=20.9,
                                  step=0.1, help="Average temperature in °C")
with col5:
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0,
                               step=0.1, help="Relative humidity in %")
with col6:
    ph = st.number_input("pH Value", min_value=0.0, max_value=14.0, value=6.5,
                         step=0.01, help="pH value of the soil (0–14)")
with col7:
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.9,
                                step=0.1, help="Annual rainfall in mm")

# ── Predict ────────────────────────────────────────────────────────────────────
st.markdown("---")
predict_btn = st.button("🔍 Recommend Crop", use_container_width=True, type="primary")

if predict_btn:
    try:
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        crop_name = crop_dict.get(int(prediction), "Unknown")

        st.markdown(
            f"""
            <div class="result-box">
                <p style="margin:0; color:#2E7D32; font-size:0.95rem; font-weight:600;">
                    ✅ Recommended Crop
                </p>
                <p class="result-crop">🌱 {crop_name}</p>
                <p style="margin:0; color:#555; font-size:0.9rem;">
                    Based on the soil and weather conditions you provided, 
                    <strong>{crop_name}</strong> is the most suitable crop to grow.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Confidence (probability) display
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_scaled)[0]
            confidence = proba.max() * 100
            st.caption(f"Model confidence: **{confidence:.1f}%**")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Streamlit · RandomForest model · MinMaxScaler preprocessing")
