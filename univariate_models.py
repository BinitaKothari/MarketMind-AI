
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "sales_data_v2.csv"
OUT = BASE / "forecast_outputs"
OUT.mkdir(exist_ok=True)

FOLDS = [68, 80, 92]
HORIZON = 12
MODELS = ["ETS", "SARIMAX", "XGBoost"]

df = pd.read_csv(DATA, parse_dates=["Week"])
df = df.sort_values(["Brand", "Market", "Week"])

series = {
    key: g.reset_index(drop=True)
    for key, g in df.groupby(["Brand", "Market"])
}

assert len(series) == 16
assert all(len(g) == 104 for g in series.values())


def fourier(start, length):
    t = np.arange(start, start + length)
    return np.column_stack([
        np.sin(2 * np.pi * t / 52.18),
        np.cos(2 * np.pi * t / 52.18)
    ])


def ets_forecast(y, horizon):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated"
        ).fit(optimized=True)

    return np.maximum(
        0, np.asarray(model.forecast(horizon))
    )


def sarimax_forecast(y, horizon):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            y,
            exog=fourier(0, len(y)),
            order=(1, 0, 1),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False, maxiter=100)

    result = model.get_forecast(
        steps=horizon,
        exog=fourier(len(y), horizon)
    )

    return np.maximum(
        0, np.asarray(result.predicted_mean)
    )


def features(history, index):
    h = np.asarray(history, dtype=float)
    week = index % 52.18

    return {
        "lag_1": h[-1],
        "lag_2": h[-2],
        "lag_4": h[-4],
        "lag_8": h[-8],
        "lag_12": h[-12],
        "mean_4": h[-4:].mean(),
        "mean_12": h[-12:].mean(),
        "std_4": h[-4:].std(),
        "week_sin": np.sin(2 * np.pi * week / 52.18),
        "week_cos": np.cos(2 * np.pi * week / 52.18),
        "time_index": index
    }


def build_xgb_training(cutoff):
    rows, targets = [], []

    for (brand, market), group in series.items():
        y = group["Units_Sold"].to_numpy(dtype=float)

        for i in range(12, cutoff):
            row = features(y[:i], i)
            row["Brand"] = brand
            row["Market"] = market
            rows.append(row)
            targets.append(y[i])

    X = pd.get_dummies(
        pd.DataFrame(rows),
        columns=["Brand", "Market"],
        dtype=int
    )

    return X, np.asarray(targets)


def train_xgb(cutoff):
    X, y = build_xgb_training(cutoff)

    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2
    )

    model.fit(X, y)
    return model, X.columns


def xgb_forecast(
    model, columns, history,
    brand, market, horizon
):
    values = list(np.asarray(history, dtype=float))
    predictions = []

    for step in range(horizon):
        row = features(values, len(values))
        row["Brand"] = brand
        row["Market"] = market

        X = pd.get_dummies(
            pd.DataFrame([row]),
            columns=["Brand", "Market"],
            dtype=int
        ).reindex(columns=columns, fill_value=0)

        pred = max(0.0, float(model.predict(X)[0]))
        predictions.append(pred)
        values.append(pred)

    return np.asarray(predictions)


def get_metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    error = forecast - actual
    denominator = np.abs(actual).sum()

    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE": (
            np.abs(error).sum() / denominator * 100
            if denominator else np.nan
        ),
        "Bias_Percent": (
            error.sum() / denominator * 100
            if denominator else np.nan
        )
    }


# Rolling-origin backtesting
rows = []

for fold, cutoff in enumerate(FOLDS, start=1):
    print(f"Running fold {fold}...")

    xgb_model, columns = train_xgb(cutoff)

    for (brand, market), group in series.items():
        y = group["Units_Sold"].to_numpy(dtype=float)
        train = y[:cutoff]
        actual = y[cutoff:cutoff + HORIZON]

        predictions = {
            "ETS": ets_forecast(train, HORIZON),
            "SARIMAX": sarimax_forecast(train, HORIZON),
            "XGBoost": xgb_forecast(
                xgb_model, columns, train,
                brand, market, HORIZON
            )
        }

        for name, forecast in predictions.items():
            for step, (a, p) in enumerate(
                zip(actual, forecast), start=1
            ):
                rows.append({
                    "Brand": brand,
                    "Market": market,
                    "Fold": fold,
                    "Model": name,
                    "Week": group["Week"].iloc[cutoff + step - 1],
                    "Horizon_Step": step,
                    "Actual": a,
                    "Forecast": round(float(p), 2)
                })

backtest = pd.DataFrame(rows)
backtest.to_csv(
    OUT / "univariate_backtest.csv", index=False
)

# Calculate metrics across folds
metric_rows = []

for keys, group in backtest.groupby(
    ["Brand", "Market", "Model"]
):
    brand, market, model = keys
    metric_rows.append({
        "Brand": brand,
        "Market": market,
        "Model": model,
        **get_metrics(
            group["Actual"],
            group["Forecast"]
        )
    })

metrics = pd.DataFrame(metric_rows)
metrics.to_csv(
    OUT / "univariate_metrics.csv", index=False
)

# Train on full history and forecast 12 weeks
xgb_model, columns = train_xgb(104)
future_rows = []

for (brand, market), group in series.items():
    y = group["Units_Sold"].to_numpy(dtype=float)

    forecasts = {
        "ETS": ets_forecast(y, HORIZON),
        "SARIMAX": sarimax_forecast(y, HORIZON),
        "XGBoost": xgb_forecast(
            xgb_model, columns, y,
            brand, market, HORIZON
        )
    }

    dates = pd.date_range(
        group["Week"].iloc[-1] + pd.Timedelta(weeks=1),
        periods=HORIZON,
        freq="W-MON"
    )

    for model, predictions in forecasts.items():
        for date, value in zip(dates, predictions):
            future_rows.append({
                "Week": date,
                "Brand": brand,
                "Market": market,
                "Model": model,
                "Forecast_Units": round(float(value), 2)
            })

future = pd.DataFrame(future_rows)
future.to_csv(
    OUT / "univariate_future.csv", index=False
)

assert len(backtest) == 16 * 3 * 3 * 12
assert len(metrics) == 16 * 3
assert len(future) == 16 * 3 * 12
assert backtest["Forecast"].notna().all()
assert future["Forecast_Units"].notna().all()

print("\nMODEL COMPARISON")
print(
    metrics.groupby("Model")["WAPE"]
    .mean().sort_values().round(2)
)
print("\nVALIDATION PASSED!")
