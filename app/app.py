
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import shap
import numpy as np

@st.cache_resource
def load_shap_explainer():

    model = load_model()

    explainer = shap.TreeExplainer(
        model.named_steps["classifier"]
    )

    return explainer

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #2563eb;
    }
    .subtitle {
        font-size: 16px;
        color: #64748b;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="main-title">Customer Churn Analytics</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-powered customer churn prediction and retention insights</p>',
    unsafe_allow_html=True
)

st.divider()
# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
DATA_PATH = BASE_DIR / "data" / "cleaned_telco_churn.csv"


# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
df = load_data()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("About Project")

    st.write(
        "This application predicts customer churn "
        "using a trained Machine Learning model."
    )

    st.divider()

    st.write("**Model:** Tuned Random Forest")
    st.write("**Dataset:** IBM Telco Customer Churn")
    st.write("**Framework:** Streamlit")

    st.divider()

    st.subheader("Model Performance")

    st.metric("Accuracy", "76.37%")
    st.metric("Precision", "53.41%")
    st.metric("Recall", "83.91%")
    st.metric("ROC-AUC", "0.8653")

    st.caption(
        "Performance measured on the project's test dataset."
    )


# ==========================================
# 5. MAIN HEADING
# ==========================================

st.title("Customer Churn Prediction")

st.caption(
    "An ML-powered customer churn prediction "
    "and retention analytics application."
)

st.divider()


# ==========================================
# 6. CUSTOMER ANALYTICS DASHBOARD
# ==========================================

st.header("Customer Analytics Dashboard")

dashboard_df = df.copy()

# Convert Yes/No into 1/0

dashboard_df["Churn_Binary"] = (
    dashboard_df["Churn"].map({
        "No": 0,
        "Yes": 1,
        0: 0,
        1: 1
    })
)

# Check for invalid values

if dashboard_df["Churn_Binary"].isna().any():
    st.error("Invalid values found in the Churn column.")
    st.stop()


# ------------------------------------------
# A. KEY BUSINESS METRICS
# ------------------------------------------

total_customers = len(dashboard_df)

churned_customers = int(
    dashboard_df["Churn_Binary"].sum()
)

churn_rate = (
    dashboard_df["Churn_Binary"].mean() * 100
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Churned Customers",
    f"{churned_customers:,}"
)

col3.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%"
)


st.divider()


# ------------------------------------------

# ------------------------------------------
# B-E. CHURN ANALYTICS DASHBOARD
# ------------------------------------------

# Calculate all chart data

churn_counts = (
    dashboard_df["Churn_Binary"]
    .map({0: "Stayed", 1: "Churned"})
    .value_counts()
    .reindex(["Stayed", "Churned"])
)

contract_churn = (
    dashboard_df.groupby("Contract")["Churn_Binary"]
    .mean().mul(100).sort_values(ascending=False)
)

internet_churn = (
    dashboard_df.groupby("InternetService")["Churn_Binary"]
    .mean().mul(100).sort_values(ascending=False)
)

payment_churn = (
    dashboard_df.groupby("PaymentMethod")["Churn_Binary"]
    .mean().mul(100).sort_values(ascending=False)
)

# First row: Distribution + Contract

col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn Distribution")
    st.bar_chart(churn_counts)

with col2:
    st.subheader("Churn by Contract Type")
    st.bar_chart(contract_churn)
    st.caption("Churn percentage within each contract group.")

# Second row: Internet + Payment

col3, col4 = st.columns(2)

with col3:
    st.subheader("Churn by Internet Service")
    st.bar_chart(internet_churn)
    st.caption("Churn percentage within each internet service group.")

with col4:
    st.subheader("Churn by Payment Method")
    st.bar_chart(payment_churn)
    st.caption("Churn percentage within each payment method group.")

st.divider()


# ------------------------------------------
# F. DOWNLOAD ANALYTICS REPORT
# ------------------------------------------

st.subheader("Download Analytics Report")

report_df = dashboard_df.copy()

report_df["Churn"] = report_df["Churn_Binary"].map({
    0: "No",
    1: "Yes"
})

report_df = report_df.drop(
    columns=["Churn_Binary"]
)

csv_data = report_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Customer Analytics CSV",
    data=csv_data,
    file_name="customer_churn_analytics.csv",
    mime="text/csv"
)

st.success("Customer analytics dashboard loaded successfully!")

st.divider()


# ==========================================
# 7. CUSTOMER INPUT FORM
# ==========================================

st.header("Customer Information")

st.write(
    "Enter customer details to predict "
    "the probability of churn."
)

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        dependents = st.selectbox(
            "Dependents",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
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
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        use_container_width=True
    )


# ==========================================
# 8. CHURN PREDICTION
# ==========================================


if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame([customer_data])

    churn_probability = model.predict_proba(input_df)[0][1]

    # --------------------------------------
    # SHAP EXPLANATION
    # --------------------------------------

    explainer = load_shap_explainer()

    # Apply the same preprocessing used during training
    transformed_input = model.named_steps["preprocessor"].transform(input_df)

    # Calculate SHAP values
    shap_values = explainer.shap_values(transformed_input)

    # Extract SHAP values for Churn = 1
    if isinstance(shap_values, list):
        customer_shap = shap_values[1][0]

    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            customer_shap = shap_values[0, :, 1]
        else:
            customer_shap = shap_values[0]

    # Get transformed feature names
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    # Create explanation dataframe
    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Impact": customer_shap
    })

    # Sort by absolute impact
    shap_df["Absolute Impact"] = shap_df["SHAP Impact"].abs()

    top_features = shap_df.sort_values(
        "Absolute Impact",
        ascending=False
    ).head(5)

    st.divider()
    st.header("Prediction Results")

    # Risk segmentation

    if churn_probability < 0.30:
        risk_level = "LOW RISK"
        risk_color = "🟢"
        risk_description = "Customer is less likely to leave."

    elif churn_probability <= 0.60:
        risk_level = "MEDIUM RISK"
        risk_color = "🟡"
        risk_description = "Customer needs attention."

    else:
        risk_level = "HIGH RISK"
        risk_color = "🔴"
        risk_description = "Customer has a high probability of leaving."

    # Result cards

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Customer Risk",
            risk_level
        )

    st.progress(float(churn_probability))

    st.markdown(f"### {risk_color} {risk_level}")
    st.write(risk_description)


    # --------------------------------------
    # WHY THIS CUSTOMER IS AT RISK
    # --------------------------------------

    st.divider()

    st.subheader("Why This Customer May Churn?")

    st.write(
        "These are the five features with the strongest "
        "influence on this customer's model prediction."
    )

    # Prepare chart data
    chart_df = top_features[
        ["Feature", "SHAP Impact"]
    ].copy()

    # Clean feature names
    chart_df["Feature"] = (
        chart_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
    )

    chart_df = chart_df.set_index("Feature")

    st.bar_chart(chart_df)

    st.caption(
        "Positive values push the prediction towards churn. "
        "Negative values push it away from churn."
    )

    # Show detailed values
    st.dataframe(
        chart_df.style.format("{:.4f}"),
        use_container_width=True
    )


    # Retention recommendations

    st.divider()
    st.subheader("Recommended Retention Actions")

    recommendations = []

    if contract == "Month-to-month":
        recommendations.append(
            "Offer incentives for a longer-term contract."
        )

    if payment_method == "Electronic check":
        recommendations.append(
            "Promote automatic payment methods."
        )

    if online_security == "No":
        recommendations.append(
            "Offer an Online Security package."
        )

    if tech_support == "No":
        recommendations.append(
            "Offer a Tech Support package."
        )

    if monthly_charges > 80:
        recommendations.append(
            "Review pricing and offer suitable discounts."
        )

    if churn_probability >= 0.60:

        if not recommendations:
            recommendations.append(
                "Provide personalized retention support."
            )

        for action in recommendations:
            st.markdown(f"- 📌 {action}")

    elif churn_probability >= 0.30:

        st.info(
            "Monitor this customer and consider suitable retention offers."
        )

    else:

        st.success(
            "Maintain engagement through regular customer support."
        )

    st.caption(
        "Retention recommendations are rule-based suggestions, "
        "not guaranteed churn prevention strategies."
    )
