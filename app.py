
import streamlit as st
import joblib

st.title("UPI Fraud Detection")

model = joblib.load("upi_fraud_model.pkl")
features = joblib.load("model_features.pkl")

st.write("Model loaded successfully!")
