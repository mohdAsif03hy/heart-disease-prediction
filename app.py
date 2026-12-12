
import streamlit as st
import pandas as pd
import joblib

# Load trained model and preprocessing files
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("Heart stroke prediction by asif'model ")
st.markdown("provide the following details")
age = st.slider("Age", 18, 100, 25)
sex = st.selectbox("Sex", ["Male", "Female"])
Chest_pain = st.selectbox("Chest pain type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.slider("Resting blood pressure (mm Hg)", 80, 200, 120)
cholesterol = st.slider("Cholesterol (mg/dL)", 100, 400, 200)
fasting_bs = st.selectbox("Fasting blood sugar > 120 mg/dL", ["Yes", "No"])
resting_ecg = st.selectbox("Resting electrocardiographic results", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
max_heart_rate = st.slider("Maximum heart rate achieved", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-induced angina", ["Yes", "No"])
oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("Slope of the peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])

if st.button("Predict"):
    # Create a DataFrame with the input values
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [1 if sex == "Male" else 0],
        "Chest_pain": [Chest_pain],
        "resting_bp": [resting_bp],
        "cholesterol": [cholesterol],
        "fasting_bs": [1 if fasting_bs == "Yes" else 0],
        "resting_ecg": [resting_ecg],
        "max_heart_rate": [max_heart_rate],
        "exercise_angina": [1 if exercise_angina == "Yes" else 0],
        "oldpeak": [oldpeak],
        "st_slope": [st_slope]
    })

    # Ensure the input data has the same columns as expected by the model
    input_data = input_data.reindex(columns=expected_columns, fill_value=0)

    # Scale the input data
    scaled_input = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_input)

    # Display result
    if prediction[0] == 1:
        st.error("The model predicts that you are at risk of heart stroke.")
    else:
        st.success("The model predicts that you are not at risk of heart stroke.")
