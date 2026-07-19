import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the trained model and preprocessing assets
@st.cache_resource # Keeps the model loaded in memory so it's fast
def load_assets():
    model = joblib.load('random_forest_weather_model.pkl')
    # scaler = joblib.load('scaler.pkl') # Uncomment if you used a scaler
    return model

model = load_assets()

# 2. App Title and Description
st.title("⛈️ Severe Weather Prediction App")
st.write("Enter the atmospheric conditions below to predict severe weather events.")

# 3. Create Form Inputs based on your notebook's features
# (Replace these placeholders with the actual features your Random Forest model uses)
st.subheader("Atmospheric Parameters")
col1, col2 = st.columns(2)

with col1:
    temperature = st.slider("Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
    humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=60)

with col2:
    wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, value=15.0)
    pressure = st.number_input("Barometric Pressure (hPa)", min_value=900, max_value=1050, value=1013)

# 4. Predict Button
if st.button("Predict Severe Weather"):
    # Create a dataframe or numpy array with the exact same structure/order as model training
    input_data = pd.DataFrame([{
        'Temperature': temperature,
        'Humidity': humidity,
        'Wind_Speed': wind_speed,
        'Pressure': pressure
    }])
    
    # Apply the same preprocessing/scaling if applicable
    # input_data_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    # 5. Display Result
    st.subheader("Prediction Result:")
    if prediction == 1: # Assuming 1 means severe weather
        st.error(f"⚠️ Warning: Severe Weather Predicted! (Confidence: {prediction_proba[1]:.2%})")
    else:
        st.success(f"✅ Clear / Normal Weather Predicted. (Confidence: {prediction_proba[0]:.2%})")