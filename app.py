import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Fraud Detection System", layout="wide")

# Load model
model = joblib.load("fraud_model.pkl")

# Load datasets
import os

BASE_DIR = os.path.dirname(__file__)

normal_df = pd.read_csv(os.path.join(BASE_DIR, "normal_small.csv"))
fraud_df = pd.read_csv(os.path.join(BASE_DIR, "fraud_small.csv"))

features = normal_df.columns.tolist()

st.title("💳 AI Fraud Detection System")
st.write("Real-Time Digital Payment Fraud Monitoring Dashboard")

# -------------------------------
# Initialize session state
# -------------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []

if "total" not in st.session_state:
    st.session_state["total"] = 0

if "fraud_count" not in st.session_state:
    st.session_state["fraud_count"] = 0

# -------------------------------
# Metrics Dashboard
# -------------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", st.session_state["total"])
col2.metric("Frauds Detected", st.session_state["fraud_count"])

rate = 0
if st.session_state["total"] > 0:
    rate = (st.session_state["fraud_count"] / st.session_state["total"]) * 100

col3.metric("Detection Rate (%)", round(rate, 2))

st.divider()

# -------------------------------
# Generate Transactions
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    if st.button("Generate Normal Transaction"):
        st.session_state["transaction"] = normal_df.sample(1)

with col2:
    if st.button("Generate Fraud Scenario"):
        st.session_state["transaction"] = fraud_df.sample(1)

# -------------------------------
# Input Section
# -------------------------------
st.subheader("Transaction Details")

inputs = {}

for f in features:
    val = 0.0
    if "transaction" in st.session_state:
        val = float(st.session_state["transaction"][f].values[0])
    inputs[f] = st.number_input(f, value=val)

# -------------------------------
# Detection
# -------------------------------
if st.button("Check Transaction"):

    input_df = pd.DataFrame([inputs])

    prob = model.predict_proba(input_df)[0][1]
    risk_score = round(prob * 100, 2)

    st.session_state["total"] += 1

    status = "LOW"
    if risk_score > 70:
        status = "HIGH"
        st.session_state["fraud_count"] += 1
    elif risk_score > 30:
        status = "MEDIUM"

    # -------------------------------
    # Result Section
    # -------------------------------
    st.subheader("Fraud Detection Result")

    st.write("Fraud Probability:", prob)
    st.write("Risk Score:", risk_score)

    # Risk Bar
    st.progress(risk_score / 100)

    if status == "HIGH":
        st.error("🚨 HIGH RISK — Transaction Blocked")
    elif status == "MEDIUM":
        st.warning("⚠ MEDIUM RISK — OTP Verification Required")
    else:
        st.success("✅ LOW RISK — Transaction Approved")

    # Explanation
    st.info("Transaction shows deviation from normal behavioral patterns")

    # Save history
    st.session_state["history"].append({
        "Risk Score": risk_score,
        "Status": status
    })

st.divider()

# -------------------------------
# Fraud Alerts Panel
# -------------------------------
st.subheader("🚨 Recent Fraud Alerts")

alerts = [h for h in st.session_state["history"] if h["Status"] == "HIGH"]

if len(alerts) > 0:
    st.table(pd.DataFrame(alerts[-5:]))
else:
    st.write("No high-risk transactions detected")

# -------------------------------
# Transaction History
# -------------------------------
st.subheader("📜 Transaction History")

if len(st.session_state["history"]) > 0:
    st.table(pd.DataFrame(st.session_state["history"]))
else:
    st.write("No transactions processed yet")

# -------------------------------
# Dashboard Chart
# -------------------------------
if st.session_state["total"] > 0:

    st.subheader("📊 Risk Distribution")

    low = sum(1 for h in st.session_state["history"] if h["Status"] == "LOW")
    med = sum(1 for h in st.session_state["history"] if h["Status"] == "MEDIUM")
    high = sum(1 for h in st.session_state["history"] if h["Status"] == "HIGH")

    labels = ["Low", "Medium", "High"]
    values = [low, med, high]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_title("Transaction Risk Levels")

    st.pyplot(fig)
