import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# HELPER CONVERSION FUNCTIONS
# ---------------------------------------------------------
def c_to_f(celsius):
    return (celsius * 9/5) + 32

def f_to_c(fahrenheit):
    return (fahrenheit - 32) * 5/9

# ---------------------------------------------------------
# 1. UI CONFIGURATION & SLIDERS (Celsius Inputs)
# ---------------------------------------------------------
st.set_page_config(page_title="Weather AI Capstone", page_icon="🌦️", layout="centered")

st.title("🌦️ Atmospheric Forecasting System")
st.markdown("### Dual-Target Machine Learning Framework for Temperature & Rain Prediction")
st.write("---")

st.subheader("📊 Input Today's Meteorological Data (°C)")

col1, col2 = st.columns(2)

with col1:
    tmax_c = st.slider("Today's Max Temperature (°C)", min_value=-30.0, max_value=50.0, value=24.0)
    tmin_c = st.slider("Today's Min Temperature (°C)", min_value=-30.0, max_value=50.0, value=13.0)
    prcp = st.number_input("Precipitation (inches)", min_value=0.0, max_value=10.0, value=0.0)

with col2:
    roll_3_tmax_c = st.number_input("3-Day Temp Trend (°C)", value=23.0)
    roll_14_tmax_c = st.number_input("14-Day Temp Trend (°C)", value=21.0)
    roll_3_prcp = st.number_input("3-Day Rain Trend (inches)", value=0.1)

st.write("---")

# ---------------------------------------------------------
# 2. BACKEND MODEL CONNECTION
# ---------------------------------------------------------
try:
    temp_model = joblib.load('temp_model.pkl')
    rain_model = joblib.load('rain_model.pkl')
    expected_columns = joblib.load('predictors.pkl')
    models_loaded = True
except FileNotFoundError:
    st.error("⚠️ Missing model files! Make sure you ran your ML script first so it creates the .pkl files.")
    models_loaded = False

if models_loaded:
    if st.button("🚀 Predict Tomorrow's Weather", use_container_width=True):
        
        # Convert user inputs from Celsius to Fahrenheit for model compatibility
        tmax = c_to_f(tmax_c)
        tmin = c_to_f(tmin_c)
        roll_3_tmax = c_to_f(roll_3_tmax_c)
        roll_14_tmax = c_to_f(roll_14_tmax_c)

        # Package the converted inputs into a DataFrame
        input_data = pd.DataFrame({
            'tmax': [tmax],
            'tmin': [tmin],
            'prcp': [prcp],
            'rolling_3_tmax': [roll_3_tmax],
            'rolling_14_tmax': [roll_14_tmax],
            'rolling_3_prcp': [roll_3_prcp]
        })
        
        # Fill any missing columns with 0
        for col in expected_columns:
            if col not in input_data.columns:
                input_data[col] = 0
                
        # Ensure column order matches training data
        input_data = input_data[expected_columns]
        
        # RUN ML PREDICTIONS (Model outputs in Fahrenheit)
        actual_temp_pred_f = temp_model.predict(input_data)[0]
        actual_rain_pred = rain_model.predict(input_data)[0]
        
        # Convert prediction back to Celsius for the user display
        actual_temp_pred_c = f_to_c(actual_temp_pred_f)
        
        rain_text = "Yes 🌧️" if actual_rain_pred == 1 else "No ☀️"
        
        st.success("Ensemble Model Processed Successfully!")
        
        # Display output in Celsius
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="🌡️ Predicted Max Temp", value=f"{actual_temp_pred_c:.1f} °C")
        with res_col2:
            st.metric(label="🌧️ Will it Rain?", value=rain_text)