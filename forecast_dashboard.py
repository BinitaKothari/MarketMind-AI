
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st



BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FORECAST_DIR = BASE_DIR / "forecast_outputs"


@st.cache_data
def load_forecast_data():
    sales = pd.read_csv(
        DATA_DIR / "sales_data_v2.csv",
        parse_dates=["Week"]
    )

    metrics = pd.read_csv(
        FORECAST_DIR / "baseline_model_metrics.csv"
    )

    test = pd.read_csv(
        FORECAST_DIR / "baseline_test_predictions.csv",
        parse_dates=["Week"]
    )

    best = pd.read_csv(
        FORECAST_DIR / "best_models.csv"
    )

    future = pd.read_csv(
        FORECAST_DIR / "future_sales_forecasts.csv",
        parse_dates=["Week"]
    )

    return sales, metrics, test, best, future


def show_univariate_forecasting(brand, market, horizon):
    from pathlib import Path
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    base = Path(__file__).resolve().parent

    @st.cache_data
    def load_results():
        sales = pd.read_csv(
            base / "data" / "sales_data_v2.csv",
            parse_dates=["Week"]
        )
        backtest = pd.read_csv(
            base / "forecast_outputs" / "univariate_backtest.csv",
            parse_dates=["Week"]
        )
        metrics = pd.read_csv(
            base / "forecast_outputs" / "univariate_metrics.csv"
        )
        future = pd.read_csv(
            base / "forecast_outputs" / "univariate_future.csv",
            parse_dates=["Week"]
        )
        return sales, backtest, metrics, future

    try:
        sales, backtest, metrics, future = load_results()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Unable to load forecasting data: {exc}")
        return

    # Shared brand and market filters
    def select_series(data):
        return data[
            (data["Brand"] == brand)
            & (data["Market"] == market)
        ].copy()

    history = select_series(sales).sort_values("Week")
    comparison = select_series(metrics).sort_values("WAPE")
    bt = select_series(backtest)
    future_all = select_series(future)

    if (
        history.empty or comparison.empty
        or bt.empty or future_all.empty
    ):
        st.warning("No results for the selected brand and market.")
        return

    # ==========================================
    # 1. MODEL COMPARISON - COMMON SECTION
    # ==========================================

    st.subheader("Model Comparison")

    st.caption(
        "Comparison of ETS, SARIMAX and XGBoost "
        "across three rolling-origin backtesting folds."
    )

    display_metrics = comparison[
        ["Model", "WAPE", "MAE", "RMSE", "Bias_Percent"]
    ].copy()

    st.dataframe(
        display_metrics.style.format({
            "WAPE": "{:.2f}%",
            "MAE": "{:,.0f}",
            "RMSE": "{:,.0f}",
            "Bias_Percent": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # 2. ROLLING BACKTESTING - COMMON SECTION
    # ==========================================

    st.divider()
    st.subheader("Rolling Backtesting")

    st.caption(
        "Each fold uses historical data available "
        "at the forecast origin to predict 12 weeks."
    )

    fold = st.selectbox(
        "Select Backtesting Fold",
        [1, 2, 3],
        index=2,
        key="shared_uni_fold"
    )

    fold_data = bt[bt["Fold"] == fold].copy()

    # All three models are evaluated on the same dates.
    # Actual sales are displayed once.
    actual = (
        fold_data[fold_data["Model"] == "ETS"]
        .sort_values("Week")
    )

    fig_bt = go.Figure()

    fig_bt.add_trace(go.Scatter(
        x=actual["Week"],
        y=actual["Actual"],
        name="Actual Sales",
        mode="lines+markers",
        line=dict(width=3)
    ))

    for model_name in ["ETS", "SARIMAX", "XGBoost"]:
        model_data = fold_data[
            fold_data["Model"] == model_name
        ].sort_values("Week")

        fig_bt.add_trace(go.Scatter(
            x=model_data["Week"],
            y=model_data["Forecast"],
            name=model_name,
            mode="lines+markers",
            line=dict(dash="dash")
        ))

    fig_bt.update_layout(
        title=f"Actual vs Predicted - Fold {fold}",
        xaxis_title="Week",
        yaxis_title="Units Sold",
        hovermode="x unified"
    )

    st.plotly_chart(fig_bt, use_container_width=True)

    # Calculate fold-specific WAPE
    fold_rows = []

    for model_name, group in fold_data.groupby("Model"):
        actual_values = group["Actual"].to_numpy()
        forecast_values = group["Forecast"].to_numpy()

        denominator = abs(actual_values).sum()

        wape = (
            abs(forecast_values - actual_values).sum()
            / denominator * 100
            if denominator > 0 else float("nan")
        )

        fold_rows.append({
            "Model": model_name,
            "Fold": fold,
            "WAPE": wape
        })

    st.dataframe(
        pd.DataFrame(fold_rows).sort_values("WAPE"),
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # 3. INDIVIDUAL MODEL FORECASTS
    # ==========================================

    st.divider()
    st.subheader("Individual Model Forecasts")

    model = st.segmented_control(
        "Select Forecasting Model",
        ["ETS", "SARIMAX", "XGBoost"],
        default="ETS",
        width="stretch",
        key="uni_model"
    )

    if model is None:
        return

    selected_future = (
        future_all[future_all["Model"] == model]
        .sort_values("Week")
        .head(horizon)
    )

    if selected_future.empty:
        st.warning("No future forecasts available.")
        return

    fig_future = go.Figure()

    recent = history.tail(26)

    fig_future.add_trace(go.Scatter(
        x=recent["Week"],
        y=recent["Units_Sold"],
        mode="lines+markers",
        name="Historical Sales"
    ))

    fig_future.add_trace(go.Scatter(
        x=[
            history["Week"].iloc[-1],
            *selected_future["Week"].tolist()
        ],
        y=[
            history["Units_Sold"].iloc[-1],
            *selected_future["Forecast_Units"].tolist()
        ],
        mode="lines+markers",
        name=f"{model} Forecast",
        line=dict(dash="dash")
    ))

    fig_future.update_layout(
        title=f"{model} - {horizon}-Week Sales Forecast",
        xaxis_title="Week",
        yaxis_title="Units Sold",
        hovermode="x unified"
    )

    st.plotly_chart(fig_future, use_container_width=True)

    st.metric(
        f"Total Forecast Units ({horizon} Weeks)",
        f"{selected_future['Forecast_Units'].sum():,.0f}"
    )

    st.download_button(
        "Download Forecast",
        data=selected_future.to_csv(index=False),
        file_name=f"{brand}_{market}_{model}_forecast.csv",
        mime="text/csv"
    )

    st.caption(
        "All results use synthetic data. "
        "Backtesting evaluates 12-week forecasts; "
        "the selected horizon controls the future "
        "forecast display."
    )

# ==============================================
# MARKETMIND AI - FORECASTING MODE NAVIGATION
# ==============================================


def show_forecasting_dashboard():

    # Main heading
    st.title("Weekly Sales Forecasting Studio")

    st.caption(
        "MarketMind AI V2 | Synthetic FMCG Sales Data"
    )

    # Shared configuration
    st.subheader("Forecast Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        brand = st.selectbox(
            "Select Brand",
            ["FreshBite", "PureGlow", "NutriPlus", "HomeEase"],
            key="shared_brand"
        )

    with col2:
        market = st.selectbox(
            "Select Market",
            ["Germany", "India", "UK", "US"],
            key="shared_market"
        )

    with col3:
        horizon = st.selectbox(
            "Forecast Horizon",
            [4, 8, 12],
            index=2,
            format_func=lambda x: f"{x} Weeks",
            key="shared_horizon"
        )

    st.divider()

    # Mode selector
    mode = st.segmented_control(
        "Forecasting Mode",
        [
            "Univariate Forecasting",
            "Driver-Based Forecasting"
        ],
        default="Univariate Forecasting",
        label_visibility="collapsed",
        width="stretch",
        key="forecast_mode"
    )

    st.divider()

    if mode == "Univariate Forecasting":
        show_univariate_forecasting(
            brand, market, horizon
        )
    else:
        show_driver_based_forecasting(
            brand, market, horizon
        )


# ==============================================
# DRIVER-BASED FORECASTING - INITIAL INTERFACE
# ==============================================

def show_driver_based_forecasting(brand, market, horizon):

    st.header("Driver-Based Sales Forecasting")

    st.caption(
        "Scenario-Based Forecasting | "
        "Price, Distribution, Promotions and Media"
    )

    st.info(
        "This module will forecast weekly sales "
        "under different business assumptions."
    )

    col1, col2 = st.columns(2)

    with col1:
        price_change = st.slider(
            "Price Change (%)",
            min_value=-20,
            max_value=20,
            value=0,
            step=1
        )

        distribution_change = st.slider(
            "Distribution Change (percentage points)",
            min_value=-20,
            max_value=20,
            value=0,
            step=1
        )

    with col2:
        promotion = st.checkbox(
            "Run Promotion"
        )

        media_change = st.slider(
            "Marketing Spend Change (%)",
            min_value=-50,
            max_value=50,
            value=0,
            step=5
        )

    

    st.subheader("Scenario Configuration")

    st.write({
        "Brand": brand,
        "Market": market,
        "Forecast Weeks": horizon,
        "Price Change (%)": price_change,
        "Distribution Change (pp)": distribution_change,
        "Promotion": promotion,
        "Marketing Spend Change (%)": media_change
    })

    st.warning(
        "Scenario prediction is not enabled yet. "
        "We will train and validate the driver-based "
        "forecasting model before generating results."
    )
