import streamlit as st
import joblib
import pandas as pd


st.markdown("""
<style>
.title {
    font-size: 42px;
    font-weight: 800;
    white-space: nowrap;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🏦 Loan Approval Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    "Predict whether a loan application is likely to be approved "
    "using machine learning."
)

st.divider()

# Load models
log_model = joblib.load("log_model.pkl")
knn_model = joblib.load("knn_model.pkl")
nb_model = joblib.load("nb_model.pkl")



# Load preprocessing objects
education_le = joblib.load("education_encoder.pkl")
loan_le = joblib.load("target_encoder.pkl")
ohe = joblib.load("onehot_encoder.pkl")
scaler = joblib.load("scaler.pkl")

#load feature columns
feature_columns = joblib.load("feature_columns.pkl")

#model selection
st.subheader("Select Model")

model_name = st.selectbox(
    "Choose a model",
    ["Logistic Regression", "KNN", "Gaussian Naive Bayes"]
)

st.subheader("Applicant Information")

#numerical inputs one by one:

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0.0
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0.0
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    step=1
)

dependents = st.number_input(
    "Dependents",
    min_value=0,
    step=1
)

credit_score = st.number_input(
    "Credit Score",
    min_value=0,
    max_value=900,
    step=1
)

existing_loans = st.number_input(
    "Existing Loans",
    min_value=0,
    step=1
)

dti_ratio = st.number_input(
    "DTI Ratio",
    min_value=0.0,
    step=0.01
)

savings = st.number_input(
    "Savings",
    min_value=0.0
)

collateral_value = st.number_input(
    "Collateral Value",
    min_value=0.0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0.0
)

loan_term = st.number_input(
    "Loan Term",
    min_value=0,
    step=1
)

#encoder used 
education_level = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

education_encoded = education_le.transform(
    [education_level]
)[0]

#cat cols

employment_status = st.selectbox(
    "Employment Status",
    ["Salaried", "Self-employed", "Unemployed"]
)

marital_status = st.selectbox(
    "Marital Status",
    ["Married", "Single"]
)

loan_purpose = st.selectbox(
    "Loan Purpose",
    ["Car", "Education", "Home", "Personal"]
)

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

employer_category = st.selectbox(
    "Employer Category",
    ["Government", "MNC", "Private", "Unemployed"]
)

#collect all those inputs into one new_applicant DataFrame.

new_applicant = pd.DataFrame({
    "Applicant_Income": [applicant_income],
    "Coapplicant_Income": [coapplicant_income],
    "Age": [age],
    "Dependents": [dependents],
    "Credit_Score": [credit_score],
    "Existing_Loans": [existing_loans],
    "DTI_Ratio": [dti_ratio],
    "Savings": [savings],
    "Collateral_Value": [collateral_value],
    "Loan_Amount": [loan_amount],
    "Loan_Term": [loan_term],
    "Education_Level": [education_encoded],
    "Employment_Status": [employment_status],
    "Marital_Status": [marital_status],
    "Loan_Purpose": [loan_purpose],
    "Property_Area": [property_area],
    "Gender": [gender],
    "Employer_Category": [employer_category]
})

#OneHotEncode the six categorical columns in new_applicant.

cat_cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

encoded = ohe.transform(new_applicant[cat_cols])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(cat_cols),
    index=new_applicant.index
)

#combine the encoded columns with the numerical + Education_Level columns:

new_applicant = pd.concat(
    [
        new_applicant.drop(columns=cat_cols),
        encoded_df
    ],
    axis=1
)

new_applicant = new_applicant[feature_columns]

new_applicant_scaled = scaler.transform(new_applicant)


if model_name == "Logistic Regression":
    model = log_model
elif model_name == "KNN":
    model = knn_model
else:
    model = nb_model

if st.button("Predict Loan Approval"):
    prediction = model.predict(new_applicant_scaled)

    result = loan_le.inverse_transform(prediction)[0]

    probability = model.predict_proba(new_applicant_scaled)[0][1]

    st.success(f"Loan Approval: {result}")
    st.write(f"Approval Probability: {probability:.2%}")