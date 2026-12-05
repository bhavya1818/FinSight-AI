
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="FinSight AI",
    page_icon="💳",
    layout="wide"
)


# DESIGN
st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background-color: #F4F7FC;
    color: #172554;
}

/* GENERAL TEXT */
.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #263750;
}

/* HEADINGS */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #173B75 !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #101B35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* MAIN TITLE */
.main-title {
    font-size: 44px;
    font-weight: 800;
    color: #173B75 !important;
}

.subtitle {
    color: #64748B !important;
    font-size: 17px;
}

/* METRIC LABELS */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    opacity: 1 !important;
}

/* METRIC VALUES */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #173B75 !important;
    opacity: 1 !important;
}

/* INPUT LABELS */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #263750 !important;
    opacity: 1 !important;
}

/* INPUT BOXES */
.stNumberInput input,
.stTextInput input {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border: 1px solid #CBD5E1 !important;
}

/* SLIDERS */
.stSlider label,
.stSlider [data-testid="stWidgetLabel"] {
    color: #263750 !important;
}

/* BUTTONS */
.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border-radius: 9px;
    width: 100%;
    border: none;
    padding: 12px;
    font-weight: 600;
}

.stButton > button p {
    color: #FFFFFF !important;
}

/* DOWNLOAD BUTTON */
.stDownloadButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
}

.stDownloadButton > button p {
    color: #FFFFFF !important;
}

/* DIVIDERS */
hr {
    border-color: #CBD5E1 !important;
}

/* FIX 1: RECOMMENDATION MESSAGE */
[data-testid="stAlert"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* FIX 2: SIDEBAR NAVIGATION HEADING */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)



# TRAIN AI MODEL
@st.cache_resource
def train_model():

    np.random.seed(42)
    n = 2000

    data = pd.DataFrame({
        "Monthly Income": np.random.randint(10000, 100001, n),
        "Residential Stability": np.random.randint(0, 16, n),
        "Utility Payment Consistency": np.random.randint(20, 101, n),
        "Mobile Recharge Regularity": np.random.randint(20, 101, n),
        "Employment Stability": np.random.randint(0, 16, n),
        "Monthly Expense Ratio": np.random.randint(20, 101, n)
    })

    risk = (
        0.000035 * data["Monthly Income"]
        + 0.035 * data["Residential Stability"]
        + 0.035 * data["Utility Payment Consistency"]
        + 0.025 * data["Mobile Recharge Regularity"]
        + 0.035 * data["Employment Stability"]
        - 0.035 * data["Monthly Expense Ratio"]
    )

    probability = 1 / (1 + np.exp(-(risk - 4.5)))
    labels = (np.random.random(n) < probability).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2,
        random_state=42, stratify=labels
    )

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.08,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(
        y_test, model.predict(X_test)
    )

    return model, accuracy


model, accuracy = train_model()


# SIDEBAR
st.sidebar.title("💳 FinSight AI")
st.sidebar.caption("Intelligent Credit Assessment")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Home", "Credit Analysis", "About"]
)


# HOME
if page == "Home":

    st.markdown(
        '<p class="main-title">Smarter Credit Decisions.</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">AI-powered alternative credit scoring '
        'for a more inclusive financial future.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Welcome to FinSight AI")

    st.write("""
    Traditional credit scoring systems often rely on
    formal financial records and credit histories.

    FinSight AI explores how alternative data such as
    utility payment consistency, mobile recharge patterns
    and residential stability can support credit assessment.
    """)

    a, b, c = st.columns(3)

    a.metric("AI Algorithm", "XGBoost")
    b.metric("Explainability", "SHAP")
    c.metric("Model Accuracy", f"{accuracy * 100:.1f}%")

    st.divider()

    st.subheader("How It Works")

    a, b, c = st.columns(3)

    a.markdown("### 01")
    a.write("**Data Collection**")
    a.write("Collect alternative financial indicators.")

    b.markdown("### 02")
    b.write("**AI Prediction**")
    b.write("Analyse information using XGBoost.")

    c.markdown("### 03")
    c.write("**Explainable Results**")
    c.write("Understand predictions using SHAP.")


# CREDIT ANALYSIS
elif page == "Credit Analysis":

    st.markdown(
        '<p class="main-title">Credit Analysis</p>',
        unsafe_allow_html=True
    )

    st.write("Enter the applicant's information below.")

    st.divider()

    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Monthly Income (₹)",
            min_value=0,
            value=25000,
            step=1000
        )

        residency = st.number_input(
            "Years at Current Residence",
            min_value=0,
            max_value=50,
            value=3
        )

        utility = st.slider(
            "Utility Payment Consistency (%)",
            0, 100, 80
        )

    with col2:
        mobile = st.slider(
            "Mobile Recharge Regularity (%)",
            0, 100, 75
        )

        employment = st.number_input(
            "Years of Employment Stability",
            min_value=0,
            max_value=50,
            value=2
        )

        expenses = st.slider(
            "Monthly Expenses as % of Income",
            0, 100, 60
        )

    st.divider()

    if st.button("Analyse Applicant"):

        applicant = pd.DataFrame([{
            "Monthly Income": income,
            "Residential Stability": residency,
            "Utility Payment Consistency": utility,
            "Mobile Recharge Regularity": mobile,
            "Employment Stability": employment,
            "Monthly Expense Ratio": expenses
        }])

        probability = model.predict_proba(applicant)[0][1]

        credit_score = int(300 + probability * 600)

        if probability >= 0.60:
            decision = "APPROVE"
        elif probability >= 0.40:
            decision = "MANUAL REVIEW"
        else:
            decision = "REJECT"

        st.session_state["applicant"] = applicant
        st.session_state["probability"] = probability
        st.session_state["score"] = credit_score
        st.session_state["decision"] = decision

    if "applicant" in st.session_state:

        st.divider()
        st.subheader("Credit Assessment Results")

        a, b, c = st.columns(3)

        a.metric("Credit Score", f"{st.session_state['score']}/900")
        b.metric(
            "Repayment Likelihood",
            f"{st.session_state['probability'] * 100:.1f}%"
        )
        c.metric("Model Accuracy", f"{accuracy * 100:.1f}%")

        decision = st.session_state["decision"]

        if decision == "APPROVE":
            st.success("Recommendation: APPROVE")
        elif decision == "REJECT":
            st.error("Recommendation: REJECT")
        else:
            st.warning("Recommendation: MANUAL REVIEW")

        st.caption(
            "Educational demonstration only. "
            "Not a real lending decision."
        )

        st.divider()
        st.subheader("Explainable AI - SHAP Analysis")

        applicant = st.session_state["applicant"]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(applicant)

        if len(shap_values.values.shape) == 3:
            explanation = shap_values[0, :, 1]
        else:
            explanation = shap_values[0]

        importance = pd.DataFrame({
            "Feature": applicant.columns,
            "Contribution": explanation.values
        }).sort_values("Contribution")

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.tick_params(axis="both", colors="#172554")
        ax.xaxis.label.set_color("#172554")
        ax.title.set_color("#173B75")
        colors = [
            "#16A34A" if x > 0 else "#DC2626"
            for x in importance["Contribution"]
        ]

        ax.barh(
            importance["Feature"],
            importance["Contribution"],
            color=colors
        )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Contribution")
        ax.set_title("Individual Feature Impact")
        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            importance.sort_values(
                "Contribution", ascending=False
            ),
            use_container_width=True,
            hide_index=True,
            theme="light"
        )

        report = importance.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download SHAP Report",
            report,
            "FinSight_Report.csv",
            "text/csv"
        )


# ABOUT
elif page == "About":

    st.markdown(
        '<p class="main-title">About FinSight AI</p>',
        unsafe_allow_html=True
    )

    st.write("""
    FinSight AI is an educational Artificial Intelligence
    project exploring alternative data for credit risk assessment.
    """)

    st.subheader("Project Objectives")

    st.write("""
    - Explore alternative data for credit scoring.
    - Implement an XGBoost classification model.
    - Explain predictions through SHAP.
    - Demonstrate transparent AI-assisted assessment.
    """)

    st.subheader("Technology Stack")

    st.dataframe(pd.DataFrame({
        "Technology": [
            "Python", "Streamlit", "XGBoost",
            "SHAP", "Pandas", "Matplotlib"
        ],
        "Purpose": [
            "Programming",
            "Web application",
            "Machine learning",
            "Explainable AI",
            "Data processing",
            "Visualization"
        ]
    }), hide_index=True, use_container_width=True)

    

    st.caption("FinSight AI | CBSE Class XII AI Project")
