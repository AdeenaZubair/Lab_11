import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
MODEL_FILE = FOLDER / "logistic_model.joblib"

st.set_page_config(page_title="Bank Subscription Predictor", page_icon="🏦")
st.title("Bank Subscription Predictor")
st.write("Enter the customer's age and account balance to predict term deposit subscription.")

if not MODEL_FILE.exists():
    st.error("The saved model file logistic_model.joblib was not found. Run the training notebook first.")
    st.stop()

# Load the fitted pipeline; the scaler is included in the saved pipeline.
model = joblib.load(MODEL_FILE)

age = st.number_input("Age", min_value=18, max_value=100, value=35)
balance = st.number_input("Balance (EUR)", value=1000, step=100)

if st.button("Predict"):
    customer = pd.DataFrame({"age": [age], "balance": [balance]})
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")
    st.write("Prediction:", "Yes" if prediction == 1 else "No")
    st.write(f"Probability of subscription (Yes): {probability:.2%}")
