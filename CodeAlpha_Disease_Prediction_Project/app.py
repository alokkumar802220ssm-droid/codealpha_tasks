# =====================================================
# Heart Disease Prediction System
# Part 1 - Application Setup & UI
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------
# Load Trained Model & Scaler
# -----------------------------------

@st.cache_resource
def load_files():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_files()

# -----------------------------------
# Custom CSS
# -----------------------------------

st.markdown("""
<style>

/* Hide Streamlit Menu */

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Background */

.stApp{
    background-color:#F4F8FB;
}

/* Main Title */

.main-title{
    font-size:42px;
    color:#0F172A;
    font-weight:700;
}

.sub-title{
    font-size:18px;
    color:#64748B;
}

/* Cards */

.card{
    background:white;
    padding:20px;
    border-radius:18px;
    box-shadow:0px 8px 25px rgba(0,0,0,.08);
    text-align:center;
}

/* Sidebar */

section[data-testid="stSidebar"]{
    background:#0F172A;
}

section[data-testid="stSidebar"] *{
    color:white;
}

/* Button */

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    border:none;
    background:#E63946;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#c1121f;
}

/* Input Boxes */

.stNumberInput,
.stSelectbox{
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.title("❤️ Heart Disease Prediction")

st.sidebar.markdown("---")

st.sidebar.info(
"""
### About

This application predicts the likelihood of heart disease
using a Machine Learning model trained on patient health data.

**Model Features**

- Age
- Blood Pressure
- Cholesterol
- ECG
- Heart Rate
- Exercise Angina
- Old Peak
- And more...
"""
)

st.sidebar.success("Status: Model Loaded Successfully")

st.sidebar.markdown("---")

st.sidebar.write("Developed using")
st.sidebar.write("• Streamlit")
st.sidebar.write("• Scikit-Learn")
st.sidebar.write("• XGBoost")

# -----------------------------------
# Header
# -----------------------------------

st.markdown(
"""
<div class="main-title">
❤️ Heart Disease Prediction Dashboard
</div>

<div class="sub-title">
Predict heart disease risk using Machine Learning and visualize patient health insights.
</div>
""",
unsafe_allow_html=True
)

st.write("")

# -----------------------------------
# Dashboard Cards
# -----------------------------------

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class="card">
    <h4>🤖 Model</h4>
    <h2>XGBoost</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card">
    <h4>📊 Features</h4>
    <h2>13</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card">
    <h4>🎯 Output</h4>
    <h2>Binary</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="card">
    <h4>⚡ Status</h4>
    <h2>Ready</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.info(
"""
👈 Use the sidebar for information.

⬇️ In the next part, we'll create the complete patient input form with all **13 medical features**.
"""
)
# =====================================================
# Part 2 - Patient Information Form
# =====================================================

st.header("🩺 Patient Information")

st.write(
    "Please enter the patient's medical information to predict the risk of heart disease."
)

st.markdown("---")

with st.form("prediction_form"):

    left_col, right_col = st.columns(2)

    # -----------------------------
    # Left Column
    # -----------------------------

    with left_col:

        age = st.slider(
            "Age",
            min_value=20,
            max_value=100,
            value=45,
            help="Patient's age in years"
        )

        sex = st.selectbox(
            "Gender",
            options=[1, 0],
            format_func=lambda x: "Male" if x == 1 else "Female",
            help="Select the patient's gender"
        )

        cp = st.selectbox(
            "Chest Pain Type",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "Typical Angina",
                1: "Atypical Angina",
                2: "Non-Anginal Pain",
                3: "Asymptomatic"
            }[x]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        restecg = st.selectbox(
            "Resting ECG Results",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "Normal",
                1: "ST-T Wave Abnormality",
                2: "Left Ventricular Hypertrophy"
            }[x]
        )

    # -----------------------------
    # Right Column
    # -----------------------------

    with right_col:

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=60,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oldpeak = st.slider(
            "Old Peak",
            min_value=0.0,
            max_value=6.5,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "Upsloping",
                1: "Flat",
                2: "Downsloping"
            }[x]
        )

        ca = st.selectbox(
            "Major Vessels (0-4)",
            options=[0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "Normal",
                1: "Fixed Defect",
                2: "Reversible Defect",
                3: "Unknown"
            }[x]
        )

    st.markdown("---")

    predict_button = st.form_submit_button("❤️ Predict Heart Disease")

# =====================================================
# Store Input Data
# =====================================================

patient_data = np.array([
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]).reshape(1, -1)

# =====================================================
# Part 3 - Prediction Engine
# =====================================================

if predict_button:

    try:

        # -----------------------------------------
        # Scale the Input
        # -----------------------------------------

        input_data = scaler.transform(patient_data)

        # -----------------------------------------
        # Prediction
        # -----------------------------------------

        prediction = model.predict(input_data)[0]

        # -----------------------------------------
        # Prediction Probability
        # -----------------------------------------

        probability = model.predict_proba(input_data)[0]

        disease_probability = probability[1] * 100
        healthy_probability = probability[0] * 100

        st.markdown("---")

        st.header("📋 Prediction Result")

        # -----------------------------------------
        # Risk Level
        # -----------------------------------------

        if disease_probability < 30:

            risk_level = "🟢 LOW RISK"
            risk_color = "green"

        elif disease_probability < 70:

            risk_level = "🟡 MODERATE RISK"
            risk_color = "orange"

        else:

            risk_level = "🔴 HIGH RISK"
            risk_color = "red"

        # -----------------------------------------
        # Prediction Message
        # -----------------------------------------

        if prediction == 1:

            st.error("⚠ The model predicts that the patient is likely to have Heart Disease.")

        else:

            st.success("✅ The model predicts that the patient is unlikely to have Heart Disease.")

        # -----------------------------------------
        # Probability Metrics
        # -----------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "❤️ Disease Probability",
                f"{disease_probability:.2f}%"
            )

        with col2:
            st.metric(
                "💚 Healthy Probability",
                f"{healthy_probability:.2f}%"
            )

        with col3:
            st.metric(
                "📊 Risk Level",
                risk_level
            )

        st.progress(int(disease_probability))

        st.info(
            f"Estimated Heart Disease Risk: **{disease_probability:.2f}%**"
        )

    except Exception as e:

        st.error("Prediction Failed")

        st.exception(e)

        # =====================================================
# Part 4 - Dashboard & Visualizations
# =====================================================

import plotly.graph_objects as go

if predict_button:

    st.markdown("---")

    st.header("📊 Heart Disease Analysis Dashboard")

    # ---------------------------------------------
    # Circular Risk Gauge
    # ---------------------------------------------

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=disease_probability,
        title={"text": "Heart Disease Risk (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#E63946"},
            "steps": [
                {"range": [0, 30], "color": "#8BC34A"},
                {"range": [30, 70], "color": "#FFC107"},
                {"range": [70, 100], "color": "#F44336"}
            ]
        }
    ))

    gauge.update_layout(height=350)

    st.plotly_chart(gauge, use_container_width=True)

    # ---------------------------------------------
    # Probability Comparison
    # ---------------------------------------------

    st.subheader("Prediction Probability")

    probability_chart = go.Figure(
        data=[
            go.Bar(
                x=["Healthy", "Heart Disease"],
                y=[healthy_probability, disease_probability],
                text=[
                    f"{healthy_probability:.1f}%",
                    f"{disease_probability:.1f}%"
                ],
                textposition="auto"
            )
        ]
    )

    probability_chart.update_layout(
        height=400,
        xaxis_title="Prediction",
        yaxis_title="Probability (%)"
    )

    st.plotly_chart(probability_chart, use_container_width=True)

    # ---------------------------------------------
    # Patient Summary
    # ---------------------------------------------

    st.subheader("🩺 Patient Summary")

    summary = {
        "Age": age,
        "Gender": "Male" if sex == 1 else "Female",
        "Blood Pressure": trestbps,
        "Cholesterol": chol,
        "Max Heart Rate": thalach,
        "Exercise Angina": "Yes" if exang == 1 else "No",
        "Risk Level": risk_level,
        "Disease Probability": f"{disease_probability:.2f}%"
    }

    st.table(summary)

    # ---------------------------------------------
    # Recommendations
    # ---------------------------------------------

    st.subheader("💡 Health Recommendations")

    if disease_probability < 30:

        st.success("""
### ✅ Low Risk

- Continue regular exercise
- Maintain a healthy diet
- Sleep 7–8 hours daily
- Schedule routine health checkups
""")

    elif disease_probability < 70:

        st.warning("""
### 🟡 Moderate Risk

- Reduce salt and sugar intake
- Exercise regularly
- Monitor blood pressure
- Consult a physician if symptoms appear
""")

    else:

        st.error("""
### 🔴 High Risk

- Consult a cardiologist as soon as possible
- Monitor blood pressure regularly
- Follow prescribed medications
- Avoid smoking and alcohol
- Maintain a heart-healthy diet
""")

    # ---------------------------------------------
    # Disclaimer
    # ---------------------------------------------

    st.markdown("---")

    st.caption(
        "⚠️ This prediction is generated by a machine learning model and is intended "
        "for educational purposes only. It should not replace professional medical advice."
    )
    # =====================================================
# Part 5 - Report, History & Footer
# =====================================================

import datetime

if predict_button:

    st.markdown("---")

    # ---------------------------------------------
    # Prediction Report
    # ---------------------------------------------

    report = f"""
=========================================
 HEART DISEASE PREDICTION REPORT
=========================================

Date : {datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

Patient Details
-----------------------------------------
Age                 : {age}
Gender              : {"Male" if sex==1 else "Female"}
Chest Pain Type     : {cp}
Blood Pressure      : {trestbps}
Cholesterol         : {chol}
Fasting Blood Sugar : {"Yes" if fbs==1 else "No"}
Rest ECG            : {restecg}
Max Heart Rate      : {thalach}
Exercise Angina     : {"Yes" if exang==1 else "No"}
Old Peak            : {oldpeak}
Slope               : {slope}
Major Vessels       : {ca}
Thal                : {thal}

=========================================
Prediction
=========================================

Disease Probability : {disease_probability:.2f} %

Healthy Probability : {healthy_probability:.2f} %

Risk Level          : {risk_level}

=========================================
DISCLAIMER
=========================================

This prediction is generated using a
Machine Learning model and should not
replace professional medical advice.
"""

    st.download_button(
        label="📄 Download Prediction Report",
        data=report,
        file_name="Heart_Disease_Report.txt",
        mime="text/plain"
    )

    # ---------------------------------------------
    # Save Prediction History
    # ---------------------------------------------

    history = pd.DataFrame({
        "Date":[datetime.datetime.now()],
        "Age":[age],
        "Gender":["Male" if sex==1 else "Female"],
        "Blood Pressure":[trestbps],
        "Cholesterol":[chol],
        "Heart Rate":[thalach],
        "Prediction":[
            "Heart Disease"
            if prediction==1
            else "Healthy"
        ],
        "Risk":[risk_level],
        "Probability":[round(disease_probability,2)]
    })

    try:

        old = pd.read_csv("prediction_history.csv")

        history = pd.concat([old,history],ignore_index=True)

    except:

        pass

    history.to_csv(
        "prediction_history.csv",
        index=False
    )

    st.success("Prediction saved successfully.")

    st.download_button(
        "📊 Download Prediction History",
        history.to_csv(index=False),
        "prediction_history.csv",
        "text/csv"
    )

# =====================================================
# Footer
# =====================================================

st.markdown("---")

st.markdown(
"""
<div style="text-align:center;padding:20px">

<h3>❤️ Heart Disease Prediction System</h3>

<p>
Built using
<b>Python</b>,
<b>Streamlit</b>,
<b>Scikit-Learn</b>,
<b>XGBoost</b>
</p>

<p>
Machine Learning Project for Educational Purposes
</p>

</div>
""",
unsafe_allow_html=True
)