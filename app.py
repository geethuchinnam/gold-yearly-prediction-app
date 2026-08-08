import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Gold Yearly Prediction",
    page_icon="🏆",
    layout="centered"
)

st.title("🏆 Gold Yearly Prediction System")
st.write("Enter yearly details to predict the gold price trend.")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_artifacts():
    with open("New_RFRmodel.pkl", "rb") as f:   # <-- replace with your trained model file
        model = pickle.load(f)
    return model

model = load_artifacts()

# -----------------------------
# User Inputs
# -----------------------------
year = st.number_input("Year", min_value=1969, max_value=2100, value=2025)

year_open = st.number_input("Year Open Price", min_value=0.0, value=1800.0)
year_high = st.number_input("Year High Price", min_value=0.0, value=2000.0)
year_low = st.number_input("Year Low Price", min_value=0.0, value=1700.0)
year_close = st.number_input("Year Close Price", min_value=0.0, value=1850.0)

avg_closing_price = st.number_input("Average Closing Price", min_value=0.0, value=1850.0)
annual_change = st.number_input("Annual % Change", value=0.05)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Gold Price"):
    input_df = pd.DataFrame([[
        avg_closing_price,
        year_open,
        year_high,
        year_low,
        year_close,
        annual_change
    ]], columns=[
        "Average Closing Price",
        "Year Open",
        "Year High",
        "Year Low",
        "Year Close",
        "Annual % Change"
    ])

    prediction = model.predict(input_df)
    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0][1]

    st.success(f"📈 Predicted Gold Price: {prediction[0]:.2f} USD")

    if probability is not None:
        st.write(f"Confidence: {probability:.0%}")
