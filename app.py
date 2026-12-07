
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from demo_ai import generate_insight
from forecast_dashboard import show_forecasting_dashboard

# Page configuration
st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📊",
    layout="wide"
)


# MarketMind AI Navigation

page = st.sidebar.radio(
    "MarketMind AI Modules",
    [
        "Marketing Analytics",
        "Sales Forecasting"
    ]
)

if page == "Sales Forecasting":
    show_forecasting_dashboard()
    st.stop()

st.title("MarketMind AI")
st.subheader("AI-Powered Marketing Analytics Copilot")

st.caption("FMCG/CPG Marketing Analytics | Synthetic Data")

# Load data
@st.cache_data
def load_data():
    file_path = (
        Path(__file__).resolve().parent
        / "data"
        / "marketing_data.csv"
    )
    return pd.read_csv(
        file_path,
        parse_dates=["Month"]
    )

df = load_data()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

brands = st.sidebar.multiselect(
    "Select Brands",
    options=sorted(df["Brand"].unique()),
    default=sorted(df["Brand"].unique())
)

channels = st.sidebar.multiselect(
    "Select Channels",
    options=sorted(df["Channel"].unique()),
    default=sorted(df["Channel"].unique())
)

filtered_df = df[
    df["Brand"].isin(brands)
    & df["Channel"].isin(channels)
].copy()

if filtered_df.empty:
    st.warning("Please select a brand and channel.")
    st.stop()

# Calculate KPIs
total_spend = filtered_df["Marketing_Spend"].sum()
total_revenue = filtered_df["Attributed_Revenue"].sum()

roi = (
    (total_revenue - total_spend) / total_spend * 100
    if total_spend > 0 else 0
)

st.header("Executive Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Marketing Spend",
    f"${total_spend:,.0f}"
)

col2.metric(
    "Attributed Revenue",
    f"${total_revenue:,.0f}"
)

col3.metric(
    "Illustrative ROI",
    f"{roi:.1f}%"
)

st.divider()

# Channel performance chart
st.header("Channel Performance")

channel_data = (
    filtered_df.groupby("Channel", as_index=False)
    [["Marketing_Spend", "Attributed_Revenue"]]
    .sum()
)

fig1 = px.bar(
    channel_data,
    x="Channel",
    y=["Marketing_Spend", "Attributed_Revenue"],
    barmode="group",
    title="Marketing Spend vs Attributed Revenue"
)

st.plotly_chart(fig1, use_container_width=True)

# ROI by channel
channel_data["ROI"] = (
    (channel_data["Attributed_Revenue"]
     - channel_data["Marketing_Spend"])
    / channel_data["Marketing_Spend"] * 100
)

fig2 = px.bar(
    channel_data,
    x="Channel",
    y="ROI",
    title="Illustrative ROI by Channel"
)

st.plotly_chart(fig2, use_container_width=True)

# Monthly performance
st.header("Monthly Performance Trends")

monthly_data = (
    filtered_df.groupby("Month", as_index=False)
    [["Marketing_Spend", "Attributed_Revenue"]]
    .sum()
)

fig3 = px.line(
    monthly_data,
    x="Month",
    y=["Marketing_Spend", "Attributed_Revenue"],
    markers=True,
    title="Monthly Marketing Performance"
)

st.plotly_chart(fig3, use_container_width=True)

# Data explorer
st.header("Explore Marketing Data")

st.dataframe(
    filtered_df,
    use_container_width=True
)

st.download_button(
    "Download Filtered Data",
    data=filtered_df.to_csv(index=False),
    file_name="marketmind_data.csv",
    mime="text/csv"
)

st.caption(
    "All data and ROI estimates are synthetic. "
    "These are illustrative attribution metrics, "
    "not validated causal MMM results."
)


# --------------------------------------
# MarketMind AI Assistant - Demo Mode
# --------------------------------------

st.divider()

st.header("MarketMind AI Assistant")

st.caption(
    "Demo Mode | Rule-based analytics | "
    "No Claude API connection required"
)

st.info(
    "Ask questions about the currently selected "
    "brands and marketing channels."
)

example_questions = [
    "Which channel has the highest ROI?",
    "Which channel has the lowest ROI?",
    "Which channel has the highest spend?",
    "Give me a performance summary",
    "Recommend marketing budget improvements"
]

selected_question = st.selectbox(
    "Choose a sample question",
    options=example_questions
)

custom_question = st.text_input(
    "Or enter your own question",
    placeholder="e.g. Which channel has the highest ROI?"
)

if st.button("Generate Insights", type="primary"):

    question = (
        custom_question.strip()
        if custom_question.strip()
        else selected_question
    )

    with st.spinner("Analyzing marketing data..."):
        response = generate_insight(
            filtered_df,
            question
        )

    st.markdown("### MarketMind Analysis")
    st.markdown(response)
