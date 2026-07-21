import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# 1. UI CONFIGURATION & SLIDERS
# ---------------------------------------------------------
st.set_page_config(page_title="Weather AI Capstone", page_icon="🌦️", layout="centered")

st.title("🌤️ Next-Gen Weather Forecaster")
st.markdown("### Powered by a Dual-Target Ensemble Machine Learning Architecture")
st.write("---")

st.subheader("📊 Input Today's Meteorological Data")

# These sliders are exactly where tmax, tmin, and prcp get defined!
col1, col2 = st.columns(2)

with col1:
    tmax = st.slider("Today's Max Temperature (°F)", min_value=-20.0, max_value=120.0, value=75.0)
    tmin = st.slider("Today's Min Temperature (°F)", min_value=-20.0, max_value=120.0, value=55.0)
    prcp = st.number_input("Precipitation (inches)", min_value=0.0, max_value=10.0, value=0.0)

with col2:
    roll_3_tmax = st.number_input("3-Day Temp Trend (°F)", value=73.5)
    roll_14_tmax = st.number_input("14-Day Temp Trend (°F)", value=70.1)
    roll_3_prcp = st.number_input("3-Day Rain Trend (inches)", value=0.1)

st.write("---")

# ---------------------------------------------------------
# 2. BACKEND MODEL CONNECTION
# ---------------------------------------------------------
# Load your actual trained models from the .pkl files
try:
    temp_model = joblib.load('temp_model.pkl')
    rain_model = joblib.load('rain_model.pkl')
    expected_columns = joblib.load('predictors.pkl')
    models_loaded = True
except FileNotFoundError:
    st.error("⚠️ Missing model files! Make sure you ran your ML script first so it creates the .pkl files.")
    models_loaded = False

if models_loaded:
    # This button triggers the backend model
    if st.button("🚀 Predict Tomorrow's Weather", use_container_width=True):
        
        # Package the user's slider inputs into a DataFrame
        input_data = pd.DataFrame({
            'tmax': [tmax],
            'tmin': [tmin],
            'prcp': [prcp],
            'rolling_3_tmax': [roll_3_tmax],
            'rolling_14_tmax': [roll_14_tmax],
            'rolling_3_prcp': [roll_3_prcp]
        })
        
        # Fill any missing columns with 0 so the model doesn't crash
        for col in expected_columns:
            if col not in input_data.columns:
                input_data[col] = 0
                
        # Ensure columns are in the exact order the model expects
        input_data = input_data[expected_columns]
        
        # RUN THE ACTUAL ML PREDICTIONS
        actual_temp_pred = temp_model.predict(input_data)[0]
        actual_rain_pred = rain_model.predict(input_data)[0]
        
        rain_text = "Yes 🌧️" if actual_rain_pred == 1 else "No ☀️"
        
        st.success("Ensemble Model Processed Successfully!")
        
        # Displaying the results in huge, clean metric cards
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="🌡️ Predicted Max Temp", value=f"{actual_temp_pred:.2f} °F")
        with res_col2:
            st.metric(label="🌧️ Will it Rain?", value=rain_text)