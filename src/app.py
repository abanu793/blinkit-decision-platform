import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os
from openai import OpenAI

# ===============================
# STREAMLIT CONFIG
# ===============================
st.set_page_config(
    page_title="Blinkit AI Business Decision Platform",
    layout="wide",
)
st.title("Blinkit AI Business Decision Platform")

# ===============================
# OPENAI CLIENT
# ===============================
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# ===============================
# PATHS  (src is BASE)
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "ml", "models", "delay_model_final.pkl")

DATA_DIR = os.path.join(BASE_DIR, "data")
ORDERS_PATH = os.path.join(DATA_DIR, "blinkit_orders.csv")
MARKETING_PATH = os.path.join(DATA_DIR, "blinkit_marketing_performance.csv")
CUSTOMERS_PATH = os.path.join(DATA_DIR, "customers.csv")
FEEDBACK_PATH = os.path.join(DATA_DIR, "customer_feedback.csv")


# ===============================
# SAFE CSV LOADER
# ===============================
def safe_read_csv(path):
    if not os.path.exists(path):
        st.warning(f"File not found: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at: {MODEL_PATH}")
        return None, []

    model = joblib.load(MODEL_PATH)
    expected_features = [
        "order_hour",
        "order_dayofweek",
        "is_peak_hour",
        "distance_km",
        "traffic_index",
        "orders_last_15min",
        "active_riders_nearby",
        "estimated_travel_time_min",
        "rain_flag",
    ]
    return model, expected_features


model, EXPECTED_FEATURES = load_model()


# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df_orders = safe_read_csv(ORDERS_PATH)
    df_marketing = safe_read_csv(MARKETING_PATH)
    df_customers = safe_read_csv(CUSTOMERS_PATH)
    df_feedback = safe_read_csv(FEEDBACK_PATH)

    for df in [df_orders, df_marketing, df_customers, df_feedback]:
        if not df.empty:
            df.columns = df.columns.str.strip().str.lower()

    if "order_date" in df_orders.columns:
        df_orders["order_date"] = pd.to_datetime(df_orders["order_date"])

    if "date" in df_marketing.columns:
        df_marketing["date"] = pd.to_datetime(df_marketing["date"])

    if "feedback_date" in df_feedback.columns:
        df_feedback["feedback_date"] = pd.to_datetime(df_feedback["feedback_date"])

    return df_orders, df_marketing, df_customers, df_feedback


df_orders, df_marketing, df_customers, df_feedback = load_data()


# ===============================
# FEATURE BUILDER (MODEL SAFE)
# ===============================
def build_features(**kwargs):
    defaults = {
        "order_hour": 12,
        "order_dayofweek": 0,
        "is_peak_hour": 0,
        "distance_km": 5.0,
        "traffic_index": 2,
        "orders_last_15min": 10,
        "active_riders_nearby": 5,
        "estimated_travel_time_min": 20,
        "rain_flag": 0,
    }
    data = {k: kwargs.get(k, v) for k, v in defaults.items()}
    return pd.DataFrame([data])[EXPECTED_FEATURES]


# ===============================
# CUSTOMER INTELLIGENCE
# ===============================
def build_customer_intelligence(df_orders, df_customers, df_feedback):
    if df_orders.empty or df_feedback.empty:
        return pd.DataFrame()

    df_orders = df_orders.copy()
    df_feedback = df_feedback.copy()
    df_customers = df_customers.copy()

    if "is_late" not in df_orders.columns:
        if "delivery_status" in df_orders.columns:
            df_orders["is_late"] = (df_orders["delivery_status"] != "On Time").astype(
                int
            )
        else:
            df_orders["is_late"] = 0

    df_ci = df_feedback.merge(
        df_orders[["order_id", "is_late"]],
        on="order_id",
        how="left",
    )

    if "customer_id" in df_ci.columns and "customer_id" in df_customers.columns:
        df_ci = df_ci.merge(
            df_customers[["customer_id", "total_orders", "area"]],
            on="customer_id",
            how="left",
        )

    def classify(text):
        t = str(text).lower()
        if "late" in t:
            return "Late Delivery"
        if "damage" in t or "broken" in t:
            return "Damaged Item"
        if "rotten" in t or "quality" in t:
            return "Poor Quality"
        return "Other"

    df_ci["issue"] = (
        df_ci["feedback_text"].apply(classify)
        if "feedback_text" in df_ci.columns
        else "Other"
    )

    df_ci["churn_risk"] = np.where(
        (df_ci["is_late"] == 1) & (df_ci.get("total_orders", 0) < 3),
        "High",
        "Low",
    )

    return df_ci


df_ci = build_customer_intelligence(df_orders, df_customers, df_feedback)


# ===============================
# BUSINESS CONTEXT
# ===============================
def build_business_context(df_orders, df_ci):
    return {
        "total_orders": len(df_orders),
        "late_orders_pct": (
            round(df_orders.get("is_late", pd.Series()).mean() * 100, 2)
            if not df_orders.empty
            else 0
        ),
        "top_complaint": (
            df_ci["issue"].value_counts().idxmax() if not df_ci.empty else "N/A"
        ),
        "high_churn_customers": (
            (df_ci["churn_risk"] == "High").sum() if not df_ci.empty else 0
        ),
    }


# ===============================
# NAVIGATION
# ===============================
tab = st.radio(
    "Select One Option",
    [
        "Marketing Intelligence",
        "Delay Risk Predictor",
        "Customer Intelligence",
        "AI Business Assistant",
    ],
    horizontal=True,
)

# ===============================
# TAB 1 — MARKETING
# ===============================
if tab == "Marketing Intelligence" and not df_orders.empty and not df_marketing.empty:
    st.subheader("Marketing Performance")

    # -------- DAILY REVENUE --------
    revenue = (
        df_orders.groupby(df_orders["order_date"].dt.date)["order_total"]
        .sum()
        .reset_index()
        .rename(columns={"order_date": "date", "order_total": "revenue"})
    )

    # -------- DAILY SPEND --------
    spend = (
        df_marketing.groupby(df_marketing["date"].dt.date)["spend"]
        .sum()
        .reset_index()
        .rename(columns={"date": "date"})
    )

    # -------- MERGE --------
    df_daily = revenue.merge(spend, on="date", how="left").fillna(0)

    # -------- ROAS --------
    df_daily["roas"] = np.where(
        df_daily["spend"] > 0, df_daily["revenue"] / df_daily["spend"], 0
    )

    # -------- CHART 1: DAILY REVENUE --------
    fig_revenue = px.line(
        df_daily,
        x="date",
        y="revenue",
        markers=True,
        title="Daily Order Revenue",
        labels={"revenue": "Revenue", "date": "Date"},
        color_discrete_sequence=["blue"],
    )
    st.plotly_chart(fig_revenue, use_container_width=True)

    # -------- CHART 2: MARKETING SPEND (AREA CHART) --------
    fig_spend = px.area(
        df_daily,
        x="date",
        y="spend",
        title="Marketing Spend Over Time",
        labels={"spend": "Spend", "date": "Date"},
        color_discrete_sequence=["orange"],
    )
    st.plotly_chart(fig_spend, use_container_width=True)

    # -------- TABLE: REVENUE vs SPEND --------
    st.subheader("Revenue vs Spend (ROAS)")
    st.dataframe(df_daily)

    # -------- CHART 3: REVENUE vs SPEND COMPARISON --------
    fig_compare = px.line(
        df_daily,
        x="date",
        y=["revenue", "spend"],
        title="Revenue vs Marketing Spend Over Time",
        markers=True,
        labels={"value": "Amount", "variable": "Metric", "date": "Date"},
        color_discrete_map={"revenue": "green", "spend": "red"},
    )
    st.plotly_chart(fig_compare, use_container_width=True)


# ===============================
# TAB 2 — DELAY PREDICTOR
# ===============================
if tab == "Delay Risk Predictor" and model is not None:
    st.subheader("Predict Delivery Delay Risk")

    features = build_features(
        order_hour=st.slider("Order Hour", 0, 23, 18),
        order_dayofweek=st.slider("Day of Week", 0, 6, 4),
        is_peak_hour=st.selectbox("Peak Hour?", [0, 1]),
        distance_km=st.number_input("Distance (km)", 0.0, 30.0, 6.0),
        traffic_index=st.number_input("Traffic Index", 0, 10, 6),
        orders_last_15min=st.number_input("Orders last 15 min", 0, 100, 20),
        active_riders_nearby=st.number_input("Active Riders Nearby", 0, 50, 3),
        estimated_travel_time_min=st.number_input("Travel Time (min)", 0, 120, 35),
        rain_flag=st.selectbox("Rain?", [0, 1]),
    )

    prob = model.predict_proba(features)[0][1]
    if prob < 0.3:
        st.success(f"🟢 Low Risk ({prob:.0%})")
    elif prob < 0.6:
        st.warning(f"🟠 Medium Risk ({prob:.0%})")
    else:
        st.error(f"🔴 High Risk ({prob:.0%})")

# ===============================
# TAB 3 — CUSTOMER INTELLIGENCE
# ===============================
if tab == "Customer Intelligence" and not df_ci.empty:
    st.subheader("Customer Complaints & Churn Risk")

    col1, col2, col3 = st.columns(3)
    col1.metric("Complaints", len(df_ci))
    col2.metric("High Churn Risk", (df_ci["churn_risk"] == "High").sum())
    col3.metric("Top Issue", df_ci["issue"].value_counts().idxmax())

    issue_counts = (
        df_ci["issue"]
        .value_counts()
        .reset_index(name="count")
        .rename(columns={"index": "issue"})
    )

    if not issue_counts.empty:
        fig = px.bar(
            issue_counts,
            x="issue",
            y="count",
            labels={"issue": "Issue", "count": "Count"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        df_ci[["order_id", "issue", "churn_risk"]]
        if "order_id" in df_ci.columns
        else df_ci
    )


# ===============================
# TAB 4 — AI ASSISTANT
# ===============================
if tab == "AI Business Assistant":
    st.subheader("AI Business Assistant")

    question = st.text_input("Ask a business question")

    if question:
        context = build_business_context(df_orders, df_ci)

        system_prompt = f"""
You are an AI business analyst for Blinkit.
Give concise, actionable insights.

Business Context:
- Total Orders: {context['total_orders']}
- Late Delivery %: {context['late_orders_pct']}
- Top Complaint: {context['top_complaint']}
- High Churn Customers: {context['high_churn_customers']}
"""

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                temperature=0.4,
            )

            st.success(response.choices[0].message.content)

        except Exception:
            # SAFE FALLBACK (NO API, NO CRASH)
            st.warning("⚠️ AI quota exceeded. Showing default business insights.")

            fallback_insights = []

            if context["late_orders_pct"] > 20:
                fallback_insights.append(
                    "Late delivery rate is high — increase rider availability during peak hours."
                )

            if context["high_churn_customers"] > 5:
                fallback_insights.append(
                    "⚠️ High churn risk customers detected — target them with retention coupons."
                )

            if context["top_complaint"] == "Late Delivery":
                fallback_insights.append(
                    "Late delivery is the top complaint — improve dispatch prioritization."
                )

            if not fallback_insights:
                fallback_insights.append(
                    "Operations are stable — focus on improving marketing efficiency."
                )

            for insight in fallback_insights:
                st.success(insight)
