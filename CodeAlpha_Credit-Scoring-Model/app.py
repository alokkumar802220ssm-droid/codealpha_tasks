import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load("final_credit_scoring_model.pkl")
scaler = joblib.load("final_scaler.pkl")

st.set_page_config(
    page_title="Credit Scoring Model",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring Prediction System")
st.write("Predict whether a customer is creditworthy using Machine Learning.")

st.sidebar.header("Customer Details")

# -----------------------------
# User Inputs
# -----------------------------
customer_id = st.sidebar.number_input(
    "Customer ID",
    value=1001,
    step=1
)

age = st.sidebar.slider(
    "Age",
    18,
    70,
    30
)

income = st.sidebar.number_input(
    "Annual Income",
    min_value=100000,
    value=500000,
    step=10000
)

loan = st.sidebar.number_input(
    "Loan Amount",
    min_value=10000,
    value=200000,
    step=10000
)

debt = st.sidebar.number_input(
    "Existing Debt",
    min_value=0,
    value=50000,
    step=5000
)

employment = st.sidebar.slider(
    "Employment Years",
    0,
    40,
    5
)

savings = st.sidebar.number_input(
    "Savings",
    min_value=0,
    value=100000,
    step=10000
)

payment = st.sidebar.slider(
    "Payment History Score",
    0,
    100,
    70
)

defaults = st.sidebar.slider(
    "Previous Defaults",
    0,
    5,
    0
)

credit = st.sidebar.selectbox(
    "Credit History",
    ["Average", "Good", "Poor"]
)

# -----------------------------
# Encoding
# -----------------------------
credit_mapping = {
    "Average":0,
    "Good":1,
    "Poor":2
}

credit = credit_mapping[credit]

# -----------------------------
# Feature Engineering
# -----------------------------
debt_income = debt / income

loan_income = loan / income

saving_income = savings / income

financial_burden = debt + loan

networth = savings - debt

# -----------------------------
# Create DataFrame
# -----------------------------
input_df = pd.DataFrame([[
    customer_id,
    age,
    income,
    loan,
    debt,
    employment,
    savings,
    payment,
    defaults,
    credit,
    debt_income,
    loan_income,
    saving_income,
    financial_burden,
    networth
]], columns=[
    "CustomerID",
    "Age",
    "AnnualIncome",
    "LoanAmount",
    "ExistingDebt",
    "EmploymentYears",
    "Savings",
    "PaymentHistoryScore",
    "PreviousDefaults",
    "CreditHistory",
    "DebtToIncomeRatio",
    "LoanToIncomeRatio",
    "SavingsToIncomeRatio",
    "FinancialBurden",
    "NetWorthEstimate"
])

# -----------------------------
# Scaling
# -----------------------------
scaled = scaler.transform(input_df)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Credit Score"):

    prediction = model.predict(scaled)[0]

    probability = model.predict_proba(scaled)[0]

    if prediction == 1:

        st.success("✅ Customer is Creditworthy")

    else:

        st.error("❌ Customer is High Risk")

    st.subheader("Prediction Probability")

    st.write(f"Bad Credit : {probability[0]*100:.2f}%")

    st.write(f"Good Credit : {probability[1]*100:.2f}%")