import hashlib
import json
import threading
from datetime import date
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
import plotly.express as px

from src.ingestion import load_csv
from src.analytics import get_kpis, group_analysis, monthly_revenue
from src.anomaly import detect_anomalies
from src.ml import train_model
from src.agent import run_agent


st.set_page_config(
    page_title="DataMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 DataMind AI")
st.caption("Autonomous Business Intelligence Platform")

# Shared AI usage budget
@st.cache_resource
def ai_budget():
    return {
        "day": date.today(),
        "runs": 0,
        "lock": threading.Lock()
    }


def reserve_ai_run():
    budget = ai_budget()

    with budget["lock"]:

        if budget["day"] != date.today():
            budget["day"] = date.today()
            budget["runs"] = 0

        if budget["runs"] >= 25:
            return False

        budget["runs"] += 1
        return True


# Sidebar and dataset selection
st.sidebar.header("Data Source")

source = st.sidebar.radio(
    "Select dataset",
    ["Demo Dataset", "Upload CSV"]
)

demo = source == "Demo Dataset"

if demo:

    path = Path(__file__).parent / "data" / "business_data.csv"
    raw = path.read_bytes()

    st.sidebar.success("Synthetic demo dataset loaded")

else:

    uploaded = st.sidebar.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    st.sidebar.caption(
        "Use non-sensitive data only. Maximum file size: 10 MB."
    )

    if uploaded is None:
        st.info("Upload a CSV file to get started.")
        st.stop()

    if uploaded.size > 10 * 1024 * 1024:
        st.error("File exceeds 10 MB.")
        st.stop()

    raw = uploaded.getvalue()

try:
    df, report = load_csv(BytesIO(raw))
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

# Reset results when dataset changes
data_id = (hashlib.sha256(raw).hexdigest(), demo)

if st.session_state.get("data_id") != data_id:

    for key in ["anomaly_result", "ml_result", "agent_result"]:
        st.session_state.pop(key, None)

    st.session_state["data_id"] = data_id

numeric = [
    c for c in df.select_dtypes(include="number").columns
    if not c.lower().endswith("_id")
]

# Application navigation
overview, anomalies, ml, ai = st.tabs([
    "📊 Overview",
    "🔍 Anomalies",
    "🤖 Predictive ML",
    "🧠 AI Analyst"
])


# ==========================================
# TAB 1: DATA ANALYTICS
# ==========================================

with overview:

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Records", f"{report['rows']:,}")
    c2.metric("Columns", report["columns"])
    c3.metric("Missing Values", report["missing_values"])
    c4.metric("Duplicates", report["duplicate_rows"])

    if {"revenue", "quantity", "returned"}.issubset(numeric):

        kpis = get_kpis(df).iloc[0]

        st.subheader("Business Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Revenue", f"{kpis['total_revenue']:,.2f}")
        c2.metric(
            "Average Transaction",
            f"{kpis['avg_transaction_value']:,.2f}"
        )
        c3.metric("Return Rate", f"{kpis['return_rate']:.2f}%")

        st.caption("Currency is not specified in the dataset.")

    if "date" in df.columns and "revenue" in numeric:

        monthly = monthly_revenue(df)

        fig = px.line(
            monthly,
            x="month",
            y="monthly_revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )

        st.plotly_chart(fig)

    groups = [
        c for c in df.columns
        if 2 <= df[c].nunique() <= 50
    ]

    if groups and numeric:

        st.subheader("Dynamic SQL Analytics")

        c1, c2 = st.columns(2)

        group = c1.selectbox(
            "Group by",
            groups,
            index=groups.index("category") if "category" in groups else 0
        )

        metric = c2.selectbox(
            "Numerical metric",
            numeric,
            index=numeric.index("revenue") if "revenue" in numeric else 0
        )

        grouped = group_analysis(df, group, metric)

        fig = px.bar(
            grouped,
            x="group_value",
            y="total",
            color="group_value",
            title=f"{metric} by {group}"
        )

        st.plotly_chart(fig)
        st.dataframe(grouped)

    st.subheader("Data Preview")
    st.dataframe(df.head(100))

    with st.expander("Data Quality Report"):
        st.json(report)


# ==========================================
# TAB 2: ANOMALY DETECTION
# ==========================================

with anomalies:

    st.subheader("Isolation Forest Anomaly Detection")

    features = st.multiselect(
        "Select anomaly features",
        numeric,
        default=[
            c for c in ["quantity", "unit_price"]
            if c in numeric
        ]
    )

    contamination = st.slider(
        "Expected anomaly percentage",
        1, 10, 2
    )

    signature = (tuple(features), contamination)

    if st.button("Detect Anomalies"):

        try:

            with st.spinner("Analyzing transactions..."):

                results = detect_anomalies(
                    df,
                    features,
                    contamination / 100
                )

                st.session_state["anomaly_result"] = (
                    signature, results
                )

        except Exception as error:
            st.error(str(error))

    saved = st.session_state.get("anomaly_result")

    if saved and saved[0] == signature:

        results = saved[1]
        flagged = results[results["is_anomaly"]]

        st.metric("Detected Anomalies", len(flagged))
        st.dataframe(flagged.head(100))

        st.download_button(
            "Download Anomalies",
            flagged.to_csv(index=False),
            "anomalies.csv",
            "text/csv"
        )

        st.caption(
            "Anomalies are unusual observations, not confirmed fraud."
        )


# ==========================================
# TAB 3: PREDICTIVE MACHINE LEARNING
# ==========================================

with ml:

    st.subheader("Train a Predictive Model")

    target = st.selectbox(
        "Prediction target",
        df.columns,
        index=df.columns.tolist().index("returned")
        if "returned" in df.columns else 0
    )

    task = st.radio(
        "ML task",
        ["classification", "regression"],
        horizontal=True
    )

    available = [
        c for c in df.columns
        if c != target and not c.lower().endswith("_id")
    ]

    defaults = [
        c for c in [
            "region", "category",
            "quantity", "unit_price", "discount"
        ]
        if c in available
    ] if demo and target == "returned" else []

    features_ml = st.multiselect(
        "Select input features",
        available,
        default=defaults
    )

    st.caption("Exclude identifiers and target-derived features to avoid data leakage.")

    signature_ml = (target, task, tuple(features_ml))

    if st.button("Train ML Model"):

        try:

            if not 1 <= len(features_ml) <= 12:
                raise ValueError("Select 1–12 features.")

            with st.spinner("Training and evaluating model..."):

                model, metrics = train_model(
                    df, target, features_ml, task
                )

                st.session_state["ml_result"] = (
                    signature_ml, model, metrics
                )

        except Exception as error:
            st.error(str(error))

    saved_ml = st.session_state.get("ml_result")

    if saved_ml and saved_ml[0] == signature_ml:

        model, metrics = saved_ml[1], saved_ml[2]

        st.success("Model trained successfully")

        for key, value in metrics.items():
            st.metric(key.replace("_", " ").title(), f"{value:.4f}")

        st.subheader("Make a Prediction")

        with st.form("prediction_form"):

            inputs = {}

            for feature in features_ml:

                if pd.api.types.is_numeric_dtype(df[feature]):

                    inputs[feature] = st.number_input(
                        feature,
                        value=0.0
                    )

                else:

                    inputs[feature] = st.text_input(feature)

            if st.form_submit_button("Predict"):

                prediction = model.predict(
                    pd.DataFrame([inputs])
                )[0]

                st.success(f"Predicted {target}: {prediction}")


# ==========================================
# TAB 4: AGENTIC AI
# ==========================================

with ai:

    st.subheader("Autonomous AI Business Analyst")

    question = st.text_area(
        "Ask a business question",
        placeholder=(
            "Which category has the highest return rate "
            "and what should we investigate?"
        ),
        max_chars=1000
    )

    consent = st.checkbox(
        "I authorize sending my question and relevant analytical "
        "summaries to the external LLM provider."
    )

    if st.button("Run AI Agent"):

        if not question.strip():
            st.warning("Enter a question.")

        elif not consent:
            st.warning("Please authorize external AI processing.")

        elif st.session_state.get("ai_runs", 0) >= 3:
            st.warning("Session AI usage limit reached.")

        elif not reserve_ai_run():
            st.warning("Shared daily AI usage limit reached.")

        else:

            st.session_state["ai_runs"] = (
                st.session_state.get("ai_runs", 0) + 1
            )

            try:

                with st.spinner("AI agent is investigating..."):

                    result = run_agent(
                        df,
                        question,
                        demo=demo
                    )

                    st.session_state["agent_result"] = result

            except Exception as error:

                st.error(
                    f"AI request failed: {type(error).__name__}. "
                    "Check API credentials and usage limits."
                )

    result = st.session_state.get("agent_result")

    if result:

        st.markdown(result["answer"])

        with st.expander("Agent Execution Plan"):
            st.json(result["plan"])

        with st.expander("Retrieved and Computed Evidence"):
            st.code(
                json.dumps(result["evidence"], indent=2, default=str),
                language="json"
            )

        st.download_button(
            "Download AI Report",
            result["answer"],
            "datamind_ai_report.md",
            "text/markdown"
        )