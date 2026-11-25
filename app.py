import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.image("images/customer churn prediction dashboard.png", use_container_width=True)

st.sidebar.title("Churn Prediction")
st.sidebar.write("Customer Churn Dashboard")
st.sidebar.divider()
st.sidebar.write("AI & Data Science Project")
st.sidebar.write("Model: Random Forest")

st.title("Customer Churn Prediction")
st.write("This project uses machine learning to predict whether a telecom customer is likely to leave the company.")
st.subheader("Customer Churn Dashboard")

st.write("Welcome to our Customer Churn Prediction project!")

st.write("This application predicts whether a customer is likely to leave the company.")

import pandas as pd
import joblib

# Load the trained machine learning model
model = joblib.load("models/churn_model.pkl")

# Load the cleaned dataset
data = pd.read_csv("data/cleaned_churn.csv")
total_customers = len(data)

churned_customers = (data["Churn"] == "Yes").sum()

stayed_customers = (data["Churn"] == "No").sum()

churn_percentage = (churned_customers / total_customers) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Customers Churned", churned_customers)
col3.metric("Customers Stayed", stayed_customers)
col4.metric("Churn Percentage", f"{churn_percentage:.2f}%")
st.divider()
chart_data = pd.DataFrame({
    "Customer Status": ["Churned", "Stayed"],
    "Number of Customers": [churned_customers, stayed_customers]
})

col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn vs Stayed")
    st.bar_chart(
        chart_data,
        x="Customer Status",
        y="Number of Customers"
    )

with col2:
    st.subheader("Customer Churn Distribution")
    st.pyplot(
        data["Churn"].value_counts().plot.pie(
            autopct="%1.1f%%",
            labels=["Stayed", "Churned"]
        ).get_figure()
    )
st.subheader("About the Project")

st.write("""
This project uses the Telco Customer Churn dataset.
A Random Forest machine learning model predicts whether
a customer is likely to leave the telecom company or stay.
""")

# Prepare the feature columns
data = data.drop("customerID", axis=1)

X = data.drop("Churn", axis=1)

X = pd.get_dummies(X, drop_first=True)

feature_columns = X.columns
st.success("Machine learning model loaded successfully!")

st.write("Number of model features:", len(feature_columns))

st.subheader("Enter Customer Details")

gender = st.selectbox("Gender", ["Female", "Male"])

senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])

partner = st.selectbox("Partner", ["No", "Yes"])

dependents = st.selectbox("Dependents", ["No", "Yes"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])

multiple_lines = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["No", "Yes", "No internet service"]
)

device_protection = st.selectbox(
    "Device Protection",
    ["No", "Yes", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"]
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["No", "Yes", "No internet service"]
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["No", "Yes", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly_charges = st.number_input(
    "Monthly Charges ($)",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total_charges = st.number_input(
    "Total Charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=1000.0
)

if st.button("Predict Churn"):
    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [1 if senior_citizen == "Yes" else 0],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    input_encoded = pd.get_dummies(input_data, drop_first=True)

    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(input_encoded)

    if prediction[0] == "Yes":
        st.error("This customer is likely to leave.")
    else:
        st.success("This customer is likely to stay.")

        st.divider()

st.markdown(
    "<center>Customer Churn Prediction | Artificial Intelligence & Data Science Project</center>",
    unsafe_allow_html=True
)