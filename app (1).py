
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# Load saved model and feature names
model = joblib.load("upi_fraud_model.pkl")
model_features = joblib.load("model_features.pkl")

st.title("💳 UPI Fraud Detection System")
st.write("Check a UPI transaction using Machine Learning.")

st.divider()

st.subheader("Enter Transaction Details")

amount = st.number_input(
    "Transaction Amount (₹)",
    min_value=0.0,
    value=500.0
)

transaction_type = st.selectbox(
    "Transaction Type",
    ["Bank Transfer", "Bill Payment", "P2M", "P2P", "Recharge"]
)

payment_method = st.selectbox(
    "Payment Method",
    ["AutoPay", "UPI", "UPI ID", "UPI QR"]
)

transaction_status = st.selectbox(
    "Transaction Status",
    ["Failed", "Pending", "Success"]
)

sender = st.text_input("Sender ID", "USER1001")
receiver = st.text_input("Receiver ID", "USER2001")

if st.button("Predict Fraud", type="primary"):

    # Create a row with the features expected by the model
    row = {feature: 0 for feature in model_features}

    # Add numeric and categorical values where applicable
    if "Amount" in row:
        row["Amount"] = amount
    elif "amount" in row:
        row["amount"] = amount

    # Set one-hot encoded categories
    category_features = {
        "Transaction_Type": transaction_type,
        "Payment_Method": payment_method,
        "Transaction_Status": transaction_status
    }

    for prefix, value in category_features.items():
        feature_name = f"{prefix}_{value}"
        if feature_name in row:
            row[feature_name] = 1

    # Include sender/receiver if the model expects them
    if "Sender" in row:
        row["Sender"] = sender
    if "Receiver" in row:
        row["Receiver"] = receiver
    if "sender" in row:
        row["sender"] = sender
    if "receiver" in row:
        row["receiver"] = receiver

    input_df = pd.DataFrame([row], columns=model_features)

    try:
        prediction = model.predict(input_df)[0]

        st.subheader("Prediction Result")

        if int(prediction) == 1:
            st.error("⚠️ Potential Fraud Detected")
        else:
            st.success("✅ Transaction Classified as Not Fraud")

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0]
            st.write(
                f"Fraud probability: {probability[1] * 100:.2f}%"
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.info(
            "The input format may need to be adjusted to match "
            "the model's training preprocessing."
        )
