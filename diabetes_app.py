import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")
st.title("🩺 Diabetes Prediction App")
st.markdown("Enter the patient's health parameters below to predict if they are diabetic or not.")

Pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
Glucose = st.number_input("Glucose Level", min_value=0, step=1)
BP = st.number_input("Blood Pressure", min_value=0, step=1)
SkinThickness = st.number_input("Skin Thickness", min_value=0, step=1)
Insulin = st.number_input("Insulin Level", min_value=0, step=1)
BMI = st.number_input("BMI", min_value=0.0, step=0.1, format="%.1f")
DPF = st.number_input("Diabetes Pedigree Function", min_value=0.0, step=0.01, format="%.2f")
Age = st.number_input("Age", min_value=0, step=1)

if st.button("🔍 Predict"):
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')


    data = np.array([[Pregnancies, Glucose, BP, SkinThickness, Insulin, BMI, DPF, Age]])
    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)
    confidence = model.predict_proba(data_scaled)[0][prediction[0]] * 100

    if prediction[0] == 1:
        st.error(f"⚠️ The patient is likely **Diabetic** (Confidence: {confidence:.2f}%)")
    else:
        st.success(f"✅ The patient is **Not Diabetic** (Confidence: {confidence:.2f}%)")

st.markdown("---")
st.caption("Model: AdaBoost Classifier | Created by Joshua Parmar")
