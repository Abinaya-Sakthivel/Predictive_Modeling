import streamlit as st
import numpy as np
import joblib
import base64

# ================================
# Page Configuration
# ================================
st.set_page_config(page_title="Machinery Failure Prediction", layout="wide")

# ================================
# Background Image Function with Dark Blur
# ================================
def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url("data:image/png;base64,{encoded}") no-repeat center center fixed;
            background-size: cover;
            position: relative;
            color: white;
            font-weight: bold;
        }}
        .stApp::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.6); /* Dark overlay */
            backdrop-filter: blur(6px); /* Blur effect */
            z-index: 0;
        }}
        .stApp > * {{
            position: relative;
            z-index: 1;
        }}
        h1, h2, h3, h4, h5, h6, label {{
            color: #ffffff !important;
            font-weight: bold !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Add a background (replace with your image path, e.g., "factory.jpg")
add_bg_from_local("factory.jpg")

# ================================
# Load Model and Scaler
# ================================
model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")

# ================================
# Header
# ================================
st.markdown("<h1 style='text-align: center;'>⚙️ Machinery Failure Prediction System</h1>", unsafe_allow_html=True)
st.write("### Enter sensor readings to predict if the machine is likely to fail:")

# ================================
# Input Fields Layout (Balanced 6 each side)
# ================================
col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input("🌡️ Air Temperature [K]", min_value=250.0, max_value=400.0, step=0.1)
    process_temp = st.number_input("🔥 Process Temperature [K]", min_value=250.0, max_value=500.0, step=0.1)
    rotational_speed = st.number_input("⚡ Rotational Speed [rpm]", min_value=0, max_value=3000, step=1)
    torque = st.number_input("🔩 Torque [Nm]", min_value=0.0, max_value=500.0, step=0.1)
    tool_wear = st.number_input("⏱️ Tool Wear [min]", min_value=0, max_value=500, step=1)
    TWF = st.selectbox("Tool Wear Failure (TWF)", [0, 1])

with col2:
    HDF = st.selectbox("Heat Dissipation Failure (HDF)", [0, 1])
    PWF = st.selectbox("Power Failure (PWF)", [0, 1])
    OSF = st.selectbox("Overstrain Failure (OSF)", [0, 1])
    RNF = st.selectbox("Random Failures (RNF)", [0, 1])
    Type_H = st.selectbox("Product Type H", [0, 1])
    Type_L = st.selectbox("Product Type L", [0, 1])

# ================================
# Prediction
# ================================
if st.button("🔍 Predict", use_container_width=True):
    input_data = (air_temp, process_temp, rotational_speed, torque, tool_wear,
                  TWF, HDF, PWF, OSF, RNF, Type_H, Type_L)

    input_array = np.asarray(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)
    proba = model.predict_proba(input_scaled)[0][1] * 100

    if prediction[0] == 1:
        st.markdown(
            f"""
            <div style="padding:20px; background-color:#ff4c4c; border-radius:10px; text-align:center;">
                <h2 style="color:white; font-weight:bold;">⚠️ The machine is LIKELY TO FAIL</h2>
                <p style="color:white; font-size:18px;">Failure Probability: <b>{proba:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="padding:20px; background-color:#28a745; border-radius:10px; text-align:center;">
                <h2 style="color:white; font-weight:bold;">✅ The machine is NOT LIKELY TO FAIL</h2>
                <p style="color:white; font-size:18px;">Failure Probability: <b>{proba:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True
        )

# ================================
# About / Footer
# ================================
st.markdown("---")
st.markdown(
    "<h4 style='text-align: center;'>📊 Developed as part of Predictive Maintenance Project using AI4I 2020 Dataset</h4>",
    unsafe_allow_html=True
)
