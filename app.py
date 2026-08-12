import streamlit as st
import pandas as pd
import joblib
from datetime import datetime


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)
# ==========================================
# Custom CSS
# ==========================================

st.markdown(
    """
    <style>

    h1 {
        font-size: 42px !important;
        font-weight: 700 !important;
    }

    h2 {
        margin-top: 30px !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border-radius: 12px;
        padding: 15px;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-size: 18px;
        font-weight: 600;
        padding: 10px;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# Load Model & Preprocessor
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "models/decision_tree_model.pkl"
    )

    preprocessor = joblib.load(
        "models/preprocessor.pkl"
    )

    return model, preprocessor


model, preprocessor = load_model()


# ==========================================
# Header
# ==========================================

st.title("💳 Credit Card Fraud Detection")

st.markdown(
    """
    ### Machine Learning Based Fraud Detection System

    Enter transaction details below and the trained
    Decision Tree model will classify the transaction
    as **Legitimate** or **Fraudulent**.
    """
)

st.info(
    "⚠️ This is a machine-learning project for demonstration. "
    "Do not enter real credit card numbers or sensitive financial information."
)
# ==========================================
# Model Performance Dashboard
# ==========================================

st.subheader("📊 Model Performance")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Accuracy",
        "97.67%"
    )

with col2:
    st.metric(
        "Precision",
        "13.55%"
    )

with col3:
    st.metric(
        "Recall",
        "93.57%"
    )

with col4:
    st.metric(
        "F1 Score",
        "23.67%"
    )

with col5:
    st.metric(
        "ROC-AUC",
        "95.43%"
    )

st.caption(
    "Performance metrics shown for the selected Decision Tree model."
)
# ==========================================
# Dataset Statistics
# ==========================================

st.subheader("📈 Dataset Statistics")

total_transactions = 1296675
legitimate_transactions = 1289169
fraudulent_transactions = 7506
fraud_percentage = (
    fraudulent_transactions / total_transactions
) * 100

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

with col2:
    st.metric(
        "Legitimate",
        f"{legitimate_transactions:,}"
    )

with col3:
    st.metric(
        "Fraudulent",
        f"{fraudulent_transactions:,}"
    )

with col4:
    st.metric(
        "Fraud Rate",
        f"{fraud_percentage:.2f}%"
    )

st.caption(
    "Statistics are based on the Kaggle training dataset."
)
# ==========================================
# Model Comparison
# ==========================================

st.subheader("🤖 Model Comparison")

try:

    results = pd.read_csv(
        "model_results.csv"
    )

    # Round numerical values for display
    display_results = results.copy()

    numeric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    for column in numeric_columns:

        if column in display_results.columns:

            display_results[column] = (
                display_results[column] * 100
            ).round(2).astype(str) + "%"

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

except Exception as e:

    st.warning(
        f"Could not load model comparison results: {e}"
    )

# ==========================================
# Transaction Information
# ==========================================

st.subheader("💰 Transaction Information")

col1, col2, col3 = st.columns(3)

with col1:

    amount = st.number_input(
        "Transaction Amount ($)",
        min_value=1.0,
        value=100.0,
        step=1.0
    )

    category = st.selectbox(
        "Transaction Category",
        [
            "grocery_pos",
            "shopping_pos",
            "gas_transport",
            "home",
            "kids_pets",
            "entertainment",
            "food_dining",
            "personal_care",
            "health_fitness",
            "travel",
            "misc_pos",
            "misc_net",
            "shopping_net",
            "grocery_net"
        ]
    )


with col2:

    merchant = st.text_input(
        "Merchant",
        value="fraud_demo_merchant"
    )

    gender = st.selectbox(
        "Gender",
        ["M", "F"]
    )


with col3:

    card_number = st.text_input(
        "Card Number",
        value="0000000000000000",
        max_chars=16,
        type="password"
    )

    zip_code = st.number_input(
        "ZIP Code",
        min_value=1,
        max_value=99999,
        value=10001
    )


# ==========================================
# Date & Time
# ==========================================

st.subheader("🕐 Transaction Date & Time")

transaction_datetime = st.date_input(
    "Transaction Date",
    value=datetime.now().date()
)

transaction_time = st.time_input(
    "Transaction Time",
    value=datetime.now().time()
)

transaction_datetime = datetime.combine(
    transaction_datetime,
    transaction_time
)


# ==========================================
# Location Information
# ==========================================

st.subheader("📍 Location Information")

col1, col2, col3 = st.columns(3)

with col1:

    city = st.text_input(
        "City",
        value="New York"
    )

    state = st.text_input(
        "State",
        value="NY"
    )

    latitude = st.number_input(
        "Customer Latitude",
        value=40.7128,
        format="%.6f"
    )


with col2:

    longitude = st.number_input(
        "Customer Longitude",
        value=-74.0060,
        format="%.6f"
    )

    merchant_latitude = st.number_input(
        "Merchant Latitude",
        value=40.7128,
        format="%.6f"
    )

    merchant_longitude = st.number_input(
        "Merchant Longitude",
        value=-74.0060,
        format="%.6f"
    )


with col3:

    city_population = st.number_input(
        "City Population",
        min_value=1,
        value=100000
    )

    job = st.text_input(
        "Job",
        value="Software Engineer"
    )


# ==========================================
# Additional Information
# ==========================================

st.subheader("👤 Additional Information")

col1, col2 = st.columns(2)

with col1:

    first_name = st.text_input(
        "First Name",
        value="Demo"
    )

    last_name = st.text_input(
        "Last Name",
        value="User"
    )


with col2:

    street = st.text_input(
        "Street",
        value="Demo Street"
    )

    transaction_number = st.text_input(
        "Transaction Number",
        value="demo_transaction"
    )


# ==========================================
# Prediction Button
# ==========================================

st.divider()

predict_button = st.button(
    "🔍 Check Transaction",
    use_container_width=True
)


# ==========================================
# Prediction
# ==========================================

if predict_button:

    # --------------------------------------
    # Validate Card Number
    # --------------------------------------

    if not card_number.isdigit():

        st.error(
            "Please enter a valid numeric card number."
        )

        st.stop()


    # Convert card number
    cc_num = int(card_number)


    # --------------------------------------
    # Create Unix Timestamp
    # --------------------------------------

    unix_time = int(
        transaction_datetime.timestamp()
    )


    # --------------------------------------
    # Create Input DataFrame
    # --------------------------------------

    input_data = pd.DataFrame({

        "cc_num": [cc_num],

        "merchant": [merchant],

        "category": [category],

        "amt": [amount],

        "first": [first_name],

        "last": [last_name],

        "gender": [gender],

        "street": [street],

        "city": [city],

        "state": [state],

        "zip": [zip_code],

        "lat": [latitude],

        "long": [longitude],

        "city_pop": [city_population],

        "job": [job],

        "unix_time": [unix_time],

        "merch_lat": [merchant_latitude],

        "merch_long": [merchant_longitude],

        "trans_num": [transaction_number],

        "dob": ["1995-01-01"],

        "trans_date_trans_time": [
            transaction_datetime
        ]
    })


    # --------------------------------------
    # Create Date Features
    # --------------------------------------

    input_data["trans_date_trans_time"] = pd.to_datetime(
        input_data["trans_date_trans_time"]
    )

    input_data["hour"] = (
        input_data["trans_date_trans_time"].dt.hour
    )

    input_data["day"] = (
        input_data["trans_date_trans_time"].dt.day
    )

    input_data["month"] = (
        input_data["trans_date_trans_time"].dt.month
    )

    input_data["day_of_week"] = (
        input_data["trans_date_trans_time"].dt.dayofweek
    )


    # --------------------------------------
    # Remove same columns as training
    # --------------------------------------

    columns_to_drop = [
        "Unnamed: 0",
        "trans_date_trans_time",
        "first",
        "last",
        "street",
        "trans_num",
        "dob"
    ]

    # Unnamed: 0 does not exist in our input,
    # so ignore it safely.

    input_data = input_data.drop(
        columns=columns_to_drop,
        errors="ignore"
    )


    # --------------------------------------
    # Preprocess
    # --------------------------------------
    try:

        input_processed = preprocessor.transform(
            input_data
        )

        # ----------------------------------
        # Prediction
        # ----------------------------------

        prediction = model.predict(
            input_processed
        )[0]

        fraud_score = model.predict_proba(
            input_processed
        )[0][1]

        # ----------------------------------
        # Display Result
        # ----------------------------------

        st.divider()

        if prediction == 1:

            st.error(
                "🚨 FRAUDULENT TRANSACTION DETECTED"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fraud Score",
                    f"{fraud_score * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Risk Level",
                    "HIGH"
                )

            st.warning(
                "⚠️ The Decision Tree model has classified "
                "this transaction as potentially fraudulent."
            )

            st.progress(
                min(float(fraud_score), 1.0)
            )

        else:

            st.success(
                "✅ LEGITIMATE TRANSACTION"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fraud Score",
                    f"{fraud_score * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Risk Level",
                    "LOW"
                )

            st.info(
                "🛡️ The Decision Tree model has classified "
                "this transaction as legitimate."
            )

            st.progress(
                min(float(fraud_score), 1.0)
            )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )
        # ==========================================
# Model Performance Visualization
# ==========================================

st.subheader("📊 Performance Visualization")

try:

    chart_data = results.copy()

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    # Keep only available metrics
    available_metrics = [
        metric
        for metric in metrics
        if metric in chart_data.columns
    ]

    chart_data = chart_data.set_index("Model")

    st.bar_chart(
        chart_data[available_metrics]
    )

except Exception as e:

    st.warning(
        f"Could not generate performance chart: {e}"
    )
    # ==========================================
# Model Evaluation Visualizations
# ==========================================

st.subheader("📈 Model Evaluation")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Confusion Matrix")

    st.image(
        "screenshots/confusion_matrix.png",
        use_container_width=True
    )

with col2:

    st.markdown("### ROC Curve")

    st.image(
        "screenshots/roc_curve.png",
        use_container_width=True
    )
    # ==========================================
# About Project
# ==========================================

st.divider()

st.subheader("ℹ️ About This Project")

st.markdown(
    """
    **Credit Card Fraud Detection using Machine Learning**

    This project uses machine learning techniques to identify
    potentially fraudulent credit card transactions.

    **Dataset:** Kaggle Credit Card Fraud Detection Dataset

    **Algorithms Tested:**
    - Logistic Regression
    - Decision Tree
    - Random Forest

    **Selected Model:** Decision Tree

    **Best ROC-AUC:** 95.43%

    **Fraud Recall:** 93.57%

    **Technology Stack:** Python, Pandas, Scikit-learn,
    Matplotlib and Streamlit.

    This application is intended for educational and
    demonstration purposes.
    """
)