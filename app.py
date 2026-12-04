import os
import joblib
import pandas as pd
import streamlit as st

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_random_forest_model.pkl")
CSV_PATH = os.path.join(BASE_DIR, "internet_service_churn.csv")

# =========================================================
# THEME
# =========================================================
st.markdown("""
<style>
:root {
    color-scheme: light;
    --bg: #F6F2EA;
    --surface: #FFFEFC;
    --surface-2: #EFE7DB;
    --line: #DED2C2;
    --brown: #382D24;
    --body: #51463C;
    --muted: #75685C;
    --accent: #765D46;
    --accent-dark: #5B4635;
    --green-bg: #E8F1E8;
    --green: #315B3C;
    --red-bg: #F8E9E7;
    --red: #873D36;
    --amber-bg: #F6EEDC;
    --amber: #795A24;
}
html, body, [data-testid="stAppViewContainer"], .stApp {
    background: var(--bg) !important;
    color: var(--body) !important;
    font-family: Inter, "Aptos", "Arial", sans-serif !important;
}
[data-testid="stHeader"] { background: var(--bg) !important; }
.block-container { max-width: 1160px; padding: 2rem 2rem 3.5rem; }
h1, h2, h3, h4, p, label, li { color: var(--body); }
h1, h2, h3 { color: var(--brown) !important; letter-spacing: -0.025em; }
.hero {
    background: linear-gradient(120deg, #E9DFD0 0%, #F2EBDD 100%);
    border: 1px solid #D8C9B6;
    border-radius: 22px;
    padding: 34px 38px;
    margin: 4px 0 22px;
}
.eyebrow {
    color: #765D46 !important;
    text-transform: uppercase;
    letter-spacing: .13em;
    font-size: 12px;
    font-weight: 800;
    margin-bottom: 10px;
}
.hero h1 { font-size: 38px !important; line-height: 1.12; margin: 0 0 12px; }
.hero p { color: #594D41 !important; font-size: 16px; max-width: 760px; margin: 0; line-height: 1.65; }
.section-heading { margin: 26px 0 5px; }
.section-heading h2 { font-size: 24px !important; margin: 0; }
.section-heading p { color: var(--muted) !important; margin: 5px 0 0; font-size: 14px; }
.info-card, .form-card, .result-card, .metric-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 20px 22px;
}
.info-card { height: 100%; }
.info-card h3 { font-size: 17px !important; margin: 0 0 8px; }
.info-card p { color: var(--muted) !important; font-size: 14px; line-height: 1.6; margin: 0; }
.form-card { padding: 22px 24px; }
[data-testid="stForm"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 18px !important;
    padding: 22px 24px !important;
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
.stTextInput label, .stSelectbox label, label {
    color: var(--brown) !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    opacity: 1 !important;
}
.stTextInput input, .stNumberInput input, [data-baseweb="input"] input,
[data-baseweb="select"] > div, [data-baseweb="select"] [role="combobox"] {
    background: #FFFFFF !important;
    color: #382D24 !important;
    -webkit-text-fill-color: #382D24 !important;
    border: 1.4px solid #CDBEAB !important;
    border-radius: 10px !important;
    min-height: 44px;
}
[data-baseweb="select"] span, [data-baseweb="select"] div,
[data-baseweb="select"] input { color: #382D24 !important; -webkit-text-fill-color: #382D24 !important; }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"] {
    background: #FFFFFF !important; color: #382D24 !important;
}
[role="option"]:hover { background: #F0E8DC !important; }
.stTextInput input::placeholder { color: #8A7D70 !important; opacity: 1 !important; }
.stTextInput input:focus, .stNumberInput input:focus,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(118,93,70,.16) !important;
}
div.stFormSubmitButton > button, div.stButton > button {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: 11px !important;
    min-height: 49px;
    font-size: 15px !important;
    font-weight: 800 !important;
}
div.stFormSubmitButton > button p, div.stButton > button p { color: #FFFFFF !important; }
div.stFormSubmitButton > button:hover, div.stButton > button:hover {
    background: var(--accent-dark) !important; border-color: var(--accent-dark) !important;
}
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
    padding: 17px 18px !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color: var(--brown) !important; opacity: 1 !important;
}
[data-testid="stProgress"] > div { background: #E6DED2 !important; border-radius: 99px; }
[data-testid="stProgress"] [data-testid="stProgressBar"] { background: var(--accent) !important; border-radius: 99px; }
[data-testid="stExpander"] { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    background: #F0E8DC !important; color: var(--brown) !important; font-weight: 700 !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] { background: #FFFFFF !important; color: var(--brown) !important; }
hr { border-color: var(--line) !important; }
.small-note { color: var(--muted) !important; font-size: 12px; line-height: 1.55; }
.result-banner {
    border-radius: 16px; padding: 20px 22px; margin: 8px 0 16px;
    border: 1px solid var(--line);
}
.result-banner.high { background: var(--red-bg); border-color: #E7C9C4; }
.result-banner.low { background: var(--green-bg); border-color: #C9DCCB; }
.result-banner.medium { background: var(--amber-bg); border-color: #E7D7B5; }
.result-banner .status { font-size: 12px; text-transform: uppercase; letter-spacing: .12em; font-weight: 800; margin-bottom: 6px; }
.result-banner h2 { font-size: 27px !important; margin: 0 0 5px; }
.result-banner p { margin: 0; color: var(--body) !important; font-size: 14px; }
.rec-item {
    background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
    padding: 14px 16px; margin: 8px 0;
}
.rec-item strong { color: var(--brown); }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL AND REFERENCE DATA
# =========================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(CSV_PATH)

try:
    model = load_model()
    df = load_data()
    features = list(model.feature_names_in_)
except Exception as exc:
    st.error(f"Unable to load the model or dataset: {exc}")
    st.info("Check that the model and CSV files are in the same folder as app.py and that the installed scikit-learn version matches the training environment.")
    st.stop()

missing_columns = [feature for feature in features if feature not in df.columns]
if missing_columns:
    st.error(f"These model features are missing from the CSV: {missing_columns}")
    st.stop()

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def is_churn_class(value):
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "churn"}

def pretty_label(feature):
    labels = {
        "reamining_contract": "Remaining Contract",
        "remaining_contract": "Remaining Contract",
        "is_tv_subscriber": "TV Subscriber",
        "is_movie_package_subscriber": "Movie Package Subscriber",
        "subscription_age": "Subscription Age",
        "bill_avg": "Average Bill",
        "service_failure_count": "Service Failure Count",
        "download_avg": "Average Download Usage",
        "upload_avg": "Average Upload Usage",
        "download_over_limit": "Download Over Limit",
    }
    return labels.get(feature, feature.replace("_", " ").title())

def build_recommendations(customer_values, risk_level):
    suggestions = []
    contract_key = next((k for k in ("reamining_contract", "remaining_contract") if k in customer_values), None)

    if risk_level == "High":
        suggestions.append(("Prioritize personal outreach", "Contact the customer proactively and ask about their experience before they decide to leave."))
    elif risk_level == "Moderate":
        suggestions.append(("Schedule a retention check-in", "Reach out to understand whether the customer has concerns about service, value, or billing."))

    if contract_key and pd.to_numeric(customer_values.get(contract_key), errors="coerce") == 0:
        suggestions.append(("Review renewal options", "The entered remaining-contract value is 0. Consider explaining suitable renewal plans without pressuring the customer."))

    failures = pd.to_numeric(customer_values.get("service_failure_count"), errors="coerce")
    if pd.notna(failures) and failures > 0:
        suggestions.append(("Check service reliability", "Review reported service failures and resolve any outstanding technical issues."))

    over_limit = pd.to_numeric(customer_values.get("download_over_limit"), errors="coerce")
    if pd.notna(over_limit) and over_limit == 1:
        suggestions.append(("Review data allowance", "Check whether the customer's data allowance fits their usage and explain available options."))

    if not suggestions:
        suggestions.append(("Maintain a positive experience", "Continue monitoring satisfaction, service quality, and whether the current plan meets the customer's needs."))

    return suggestions[:4]

# =========================================================
# HEADER / TOP INTRO
# =========================================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">Customer Analytics • Retention Intelligence</div>
    <h1>Customer Churn Prediction</h1>
    <p>Understand the likelihood that a customer may stop using a service. Use the prediction as an early signal to support better customer relationships and retention decisions.</p>
</div>
""", unsafe_allow_html=True)

intro1, intro2, intro3 = st.columns(3)
with intro1:
    st.markdown("""
    <div class="info-card">
      <h3>What is customer churn?</h3>
      <p>Customer churn happens when a customer stops subscribing to or using a company's service.</p>
    </div>
    """, unsafe_allow_html=True)
with intro2:
    st.markdown("""
    <div class="info-card">
      <h3>Why does it matter?</h3>
      <p>Identifying customers who may leave helps a business plan timely support and improve retention.</p>
    </div>
    """, unsafe_allow_html=True)
with intro3:
    st.markdown("""
    <div class="info-card">
      <h3>How does this tool work?</h3>
      <p>A trained Random Forest model analyzes the entered customer information and estimates churn probability.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="section-heading">
  <h2>Customer assessment</h2>
  <p>Enter the customer's information below. Complete every field required by the model.</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# INPUT GROUPS
# =========================================================
groups = {
    "Subscription Details": [
        "is_tv_subscriber",
        "is_movie_package_subscriber",
        "subscription_age",
        "reamining_contract",
        "remaining_contract",
    ],
    "Billing Information": ["bill_avg"],
    "Service Usage": [
        "service_failure_count",
        "download_avg",
        "upload_avg",
        "download_over_limit",
    ],
}
grouped_features = {feature for values in groups.values() for feature in values}
groups["Other Customer Information"] = [f for f in features if f not in grouped_features]

customer_data = {}
with st.form("customer_assessment_form"):
    for group_name, group_features in groups.items():
        visible_features = [f for f in group_features if f in features]
        if not visible_features:
            continue

        st.markdown(f"### {group_name}")
        cols = st.columns(2)

        for index, feature in enumerate(visible_features):
            series = df[feature]
            numeric_series = pd.to_numeric(series, errors="coerce")
            label = pretty_label(feature)

            
            with cols[index % 2]:
                if numeric_series.notna().all() and set(numeric_series.dropna().unique()).issubset({0, 1}):
                    answer = st.selectbox(
                        label,
                        ["Select an option", "Yes", "No"],
                        key=f"input_{feature}"
                    )
                    customer_data[feature] = 1 if answer == "Yes" else 0 if answer == "No" else None

                elif numeric_series.notna().sum() >= len(series) * 0.8:
                    if feature == "reamining_contract":
                        customer_data[feature] = st.number_input(
                            label,
                            min_value=float(numeric_series.min()),
                            max_value=float(numeric_series.max()),
                            value=float(numeric_series.median()),
                            step=0.01,
                            format="%.2f",
                            key=f"input_{feature}"
                        )
                    else:
                        customer_data[feature] = st.text_input(
                            label,
                            placeholder=f"Enter {label.lower()}",
                            key=f"input_{feature}"
                        )

                else:
                    options = series.dropna().unique().tolist()
                    answer = st.selectbox(
                        label,
                        ["Select an option"] + options,
                        key=f"input_{feature}"
                    )
                    customer_data[feature] = None if answer == "Select an option" else answer

    st.markdown("")
    submitted = st.form_submit_button("Analyze Customer Churn", use_container_width=True)

# =========================================================
# PREDICTION AND RESULTS
# =========================================================
if submitted:
    errors = []
    parsed_data = {}

    for feature in features:
        value = customer_data.get(feature)
        if value is None or value == "":
            errors.append(f"Please complete {pretty_label(feature)}.")
            continue

        numeric_reference = pd.to_numeric(df[feature], errors="coerce")
        if numeric_reference.notna().sum() >= len(df[feature]) * 0.8:
            try:
                parsed_data[feature] = float(value)
            except (ValueError, TypeError):
                errors.append(f"{pretty_label(feature)} must be a valid number.")
        else:
            parsed_data[feature] = value

    if errors:
        st.error("Please review the following fields:")
        for error in errors:
            st.write(f"• {error}")
    else:
        try:
            customer_df = pd.DataFrame([parsed_data], columns=features)
            prediction = model.predict(customer_df)[0]
            predicted_churn = is_churn_class(prediction)

            if not hasattr(model, "predict_proba"):
                st.error("This model does not provide probability estimates, so a churn probability cannot be displayed.")
                st.stop()

            probabilities = model.predict_proba(customer_df)[0]
            classes = list(model.classes_)
            churn_index = next((i for i, cls in enumerate(classes) if is_churn_class(cls)), None)
            if churn_index is None:
                st.error("The model's class labels do not contain a recognizable churn class (1).")
                st.stop()

            churn_probability = float(probabilities[churn_index]) * 100
            no_churn_probability = 100 - churn_probability

            # Display risk bands as an easy-to-read presentation guide, not as model classes.
            if churn_probability >= 70:
                risk_level, risk_class = "High", "high"
                risk_description = "The model estimates a high likelihood of churn. Consider prioritizing a retention conversation."
            elif churn_probability >= 30:
                risk_level, risk_class = "Moderate", "medium"
                risk_description = "The model estimates a moderate likelihood of churn. A proactive check-in may be useful."
            else:
                risk_level, risk_class = "Low", "low"
                risk_description = "The model estimates a low likelihood of churn. Continue providing consistent service and support."

            st.markdown("---")
            st.markdown("""
            <div class="section-heading">
              <h2>Prediction report</h2>
              <p>Prediction generated from the customer information entered above.</p>
            </div>
            """, unsafe_allow_html=True)

            outcome_title = "Customer predicted to churn" if predicted_churn else "Customer predicted to stay"
            outcome_copy = "The model classifies this customer in the churn class." if predicted_churn else "The model classifies this customer in the non-churn class."

            st.markdown(f"""
            <div class="result-banner {risk_class}">
              <div class="status">{risk_level} estimated churn risk</div>
              <h2>{outcome_title}</h2>
              <p>{outcome_copy} {risk_description}</p>
            </div>
            """, unsafe_allow_html=True)

            left, right = st.columns(2)
            with left:
                st.metric("Churn probability", f"{churn_probability:.2f}%")
                st.progress(int(round(churn_probability)), text="Estimated likelihood of churn")
            with right:
                st.metric("No-churn probability", f"{no_churn_probability:.2f}%")
                st.progress(int(round(no_churn_probability)), text="Estimated likelihood of staying")

            st.markdown("### Probability comparison")
            probability_chart = pd.DataFrame({
                "Outcome": ["Churn", "No Churn"],
                "Estimated probability (%)": [churn_probability, no_churn_probability]
            }).set_index("Outcome")
            st.bar_chart(probability_chart, horizontal=True, x_label="Estimated probability (%)", y_label="")

            st.markdown("### Suggested retention actions")
            st.caption("These are general suggestions based on the entered information and prediction result. They are not explanations of what caused the prediction.")
            for title, description in build_recommendations(parsed_data, risk_level):
                st.markdown(
                    f'<div class="rec-item"><strong>{title}</strong><br><span>{description}</span></div>',
                    unsafe_allow_html=True
                )

            with st.expander("Review customer information used for this prediction"):
                display_df = customer_df.rename(columns={c: pretty_label(c) for c in customer_df.columns})
                st.dataframe(display_df, use_container_width=True, hide_index=True)

            report_csv = customer_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download prediction input (CSV)",
                data=report_csv,
                file_name="customer_churn_prediction_input.csv",
                mime="text/csv"
            )

            st.markdown("""
            <p class="small-note">
              Important: The probability is the model's estimate for the entered profile, not a guarantee that the customer will leave.
              The Low / Moderate / High labels are display bands used to make the score easier to interpret; they are not separately trained model outputs.
              Overall model accuracy must be assessed separately using a held-out, labeled test dataset.
            </p>
            """, unsafe_allow_html=True)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("If this is a scikit-learn compatibility error, use the same scikit-learn version used to train and save the model.")

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.caption("Customer Churn Intelligence • Random Forest classification • Decision-support tool")
