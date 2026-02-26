import streamlit as st
import pandas as pd
import joblib
import os

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Pharma AI Demand Forecasting",
    page_icon="💊",
    layout="centered"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
body {
    background-color: #f5f7fb;
}

.main-card {
    background-color: white;
    padding: 30px;
    border-radius: 12px;
    box-shadow: 0px 4px 20px rgba(0, 0, 0, 0.08);
}

.title {
    color: #0b5394;
    font-size: 32px;
    font-weight: 700;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 18px;
    font-weight: 600;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: gray;
    font-size: 12px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------- MODEL ----------
MODEL_PATH = "models/demand_forecast_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please train the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ---------- UI CARD ----------
st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<div class="title">💊 Pharma Demand Forecasting System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered demand prediction to optimize inventory and reduce expiry loss</div>',
    unsafe_allow_html=True
)

# Medicine selection
st.markdown('<div class="section-title">Select Medicine</div>', unsafe_allow_html=True)

medicine = st.selectbox(
    "",
    ["Paracetamol", "Cough Syrup", "Azithromycin", "Insulin", "Vitamin C"]
)

medicine_defaults = {
    "Paracetamol": {"price": 2.5, "stock": 400, "expiry": 180},
    "Cough Syrup": {"price": 45.0, "stock": 200, "expiry": 365},
    "Azithromycin": {"price": 12.0, "stock": 150, "expiry": 240},
    "Insulin": {"price": 250.0, "stock": 90, "expiry": 90},
    "Vitamin C": {"price": 1.5, "stock": 600, "expiry": 300},
}

default = medicine_defaults[medicine]

# Inputs
st.markdown('<div class="section-title">Enter Parameters</div>', unsafe_allow_html=True)

price = st.number_input("Medicine Price (₹)", value=default["price"])
stock = st.number_input("Current Stock (Units)", value=default["stock"])
expiry = st.number_input("Expiry Days Remaining", value=default["expiry"])

# Prediction button
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Predict Demand", use_container_width=True):
    input_data = pd.DataFrame({
        "price": [price],
        "stock": [stock],
        "expiry_days": [expiry]
    })

    prediction = model.predict(input_data)

    st.success(f"📦 Estimated Units Sold: {int(prediction[0])}")

st.markdown("</div>", unsafe_allow_html=True)

# ---------- FOOTER ----------
st.markdown(
    '<div class="footer">© 2026 AI Pharma Forecasting System | Developed for Industry Use</div>',
    unsafe_allow_html=True
)