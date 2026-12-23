"""Data cleaning and forecasting logic for the Gull & Grind dashboard. Used by app.py (the dashboard) and make_forecast.py (which writes forecast_2026.csv). The forecast is one regression per store; see the README for the reasoning."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA_DIR = Path(__file__).parent / "data"
PRICE_INCREASE = 1.03  # +3% on all items
PRICE_DATE = pd.Timestamp("2026-04-01")
HISTORY_START = pd.Timestamp("2022-01-01")  # origin of the time-trend variable
OLDER_STORES = ["S01", "S02", "S03", "S04"]  # stores with at least two full years of history

# Model terms and the data column each needs to vary in the training data; a term is dropped for a store if its column never changes (Brock is closed on every holiday, so it has no open holiday days to learn from).
TERM_COLUMNS = {
    "C(dow)": "dow",
    "C(month)": "month",
    "is_holiday": "is_holiday",
    "C(ev)": "ev",
    "C(brock_session)": "brock_session",
    "promo": "promo",
    "wet": "wet",
    "temp": "temp",
    "I(temp**2)": "temp",
}

# Which history each store's model learns from and whether it gets a growth trend: the four older stores use their last two years with the trend held flat at the end of the history (tested on 2024 and 2025 against 1 or 3 years and a live trend), while Niagara Falls opened in May 2024 and followed a stable seasonal pattern from November 2024, so it learns from then with no trend.
STORE_SETTINGS = {
    "S01": {"train_start": "2024-01-01", "trend": True},
    "S02": {"train_start": "2024-01-01", "trend": True},
    "S03": {"train_start": "2024-01-01", "trend": True},
    "S04": {"train_start": "2024-01-01", "trend": True},
    "S05": {"train_start": "2024-11-01", "trend": False},
}


# ------------------------------------------------------------------ loading and cleaning
def add_features(df):
    """Add the calendar columns the regressions use."""
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek.astype(str)
    df["month"] = df["date"].dt.month.astype(str)
    df["is_holiday"] = df["holiday"].notna().astype(int)
    df["ev"] = df["event"].fillna("none")
    return df


def load_raw():
    """Read the three CSV files (relative paths, so it runs from the repository)."""
    sales = pd.read_csv(DATA_DIR / "gull_grind_daily_sales.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA_DIR / "gull_grind_stores.csv")
    calendar = pd.read_csv(DATA_DIR / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    return sales, stores, calendar


def clean_sales(sales):
    """Return the cleaned daily history and a dictionary of data-quality counts: closed days become blank (not zero) so averages use open days only, open days with missing sales or customers stay blank and are skipped, and missing temperatures (one regional series) are filled by interpolating between neighbouring dates."""
    df = sales.copy()
    measures = ["customers", "coffee_sales", "ice_cream_sales", "food_sales", "total_sales"]

    closed = df["open"] == 0
    info = {
        "rows": len(df),
        "closed_days": int(closed.sum()),
        "closed_by_store": df[closed].groupby("store_id").size().to_dict(),
        "missing_sales_days": df[(df["open"] == 1) & df["total_sales"].isna()][
            ["date", "store_id"]
        ],
        "missing_temp_rows": int(df["temp_high_c"].isna().sum()),
        "missing_temp_dates": int(df.loc[df["temp_high_c"].isna(), "date"].nunique()),
    }

    daily_temp = df.groupby("date")["temp_high_c"].first().interpolate(limit_direction="both")
    df["temp_high_c"] = df["date"].map(daily_temp)
    df.loc[closed, measures + ["staff_hours"]] = np.nan

    df["temp"] = df["temp_high_c"]
    df["wet"] = (df["precip_mm"] > 1).astype(int)  # rainy or snowy day: more than 1 mm
    df = add_features(df)
    df["t"] = (df["date"] - HISTORY_START).dt.days / 365.25  # time trend in years
    df["sales_per_customer"] = df["total_sales"] / df["customers"]
    df["customers_per_staff_hour"] = df["customers"] / df["staff_hours"]
    return df, info


# ------------------------------------------------------------------ weather
def typical_weather(history):
    """Average temperature and share of wet days for each calendar date in the history."""
    daily = history.groupby("date")[["temp", "wet"]].first().reset_index()
    daily["month_day"] = daily["date"].dt.strftime("%m-%d")
    avg = daily.groupby("month_day")[["temp", "wet"]].mean().drop(index="02-29", errors="ignore")
    # smooth over a 7-day window (wrapping around the new year) so one odd day does not dominate
    wrapped = pd.concat([avg.tail(7), avg, avg.head(7)])
    return wrapped.rolling(7, center=True).mean().iloc[7:-7]


def attach_weather(rows, weather, temp_shift=0.0, shift_months=(6, 7, 8), wet_mult=1.0):
    """Give each row a temperature and a probability of a wet day (typical, or a what-if)."""
    rows = rows.copy()
    month_day = rows["date"].dt.strftime("%m-%d").replace("02-29", "02-28")
    rows["temp"] = month_day.map(weather["temp"]).to_numpy()
    rows["p_wet"] = (month_day.map(weather["wet"]).to_numpy() * wet_mult).clip(0, 1)
    in_shift_months = rows["date"].dt.month.isin(shift_months)
    rows.loc[in_shift_months, "temp"] += temp_shift
    return rows


# ------------------------------------------------------------------ models
def fit_store_model(history, store, train_start, use_trend, train_end=None):
    """Fit one store's regression on its open days; returns (model, training rows)."""
    train = history[
        (history["store_id"] == store)
        & (history["open"] == 1)
        & history["total_sales"].notna()
        & (history["date"] >= train_start)
    ]
    if train_end is not None:
        train = train[train["date"] < train_end]
    terms = [term for term, col in TERM_COLUMNS.items() if train[col].nunique() > 1]
    if use_trend:
        terms.append("t")
    model = smf.ols("np.log(total_sales) ~ " + " + ".join(terms), train).fit()
    return model, train


def predict_sales(model, train, rows):
    """Expected sales (CAD) for each row, mixing the wet-day and dry-day predictions. The model predicts log sales; exp() converts back, and exp(residual variance / 2) corrects the small downward bias of exponentiating an average of logs."""
    rows = rows.copy()
    for col in ["ev", "brock_session"]:  # categories never seen in training -> most common one
        rows.loc[~rows[col].isin(train[col].unique()), col] = train[col].mode()[0]
    smear = np.exp(model.mse_resid / 2)
    dry = np.exp(model.predict(rows.assign(wet=0))) * smear
    wet = np.exp(model.predict(rows.assign(wet=1))) * smear
    return (1 - rows["p_wet"]) * dry + rows["p_wet"] * wet


def forecast_daily(
    history, calendar, temp_shift=0.0, shift_months=(6, 7, 8), wet_mult=1.0, apply_price=True
):
    """Forecast total sales for every row of the 2026 calendar. Defaults give the 'typical weather' forecast saved in forecast_2026.csv."""
    weather = typical_weather(history)
    rows = add_features(calendar)
    rows = attach_weather(rows, weather, temp_shift, shift_months, wet_mult)
    # Hold the growth trend flat at its value on 1 Jan 2026 (the end of the history).
    rows["t"] = (pd.Timestamp("2026-01-01") - HISTORY_START).days / 365.25
    rows["forecast_total_sales"] = 0.0  # closed days stay at zero
    for store, setting in STORE_SETTINGS.items():
        model, train = fit_store_model(history, store, setting["train_start"], setting["trend"])
        open_rows = rows[(rows["store_id"] == store) & (rows["open"] == 1)]
        rows.loc[open_rows.index, "forecast_total_sales"] = predict_sales(model, train, open_rows)
    if apply_price:  # the 3% increase is applied once, from 1 April 2026
        rows.loc[rows["date"] >= PRICE_DATE, "forecast_total_sales"] *= PRICE_INCREASE
    return rows


# ------------------------------------------------------------------ checking the forecast
def weekly_error(df, forecast_col="forecast"):
    """Average |actual - forecast| / actual x 100 over store-weeks (Monday to Sunday). This is the same measure the course uses to score forecast_2026.csv."""
    week = df["date"].dt.to_period("W-SUN")
    weekly = df.groupby(["store_id", week]).agg(
        actual=("total_sales", "sum"), forecast=(forecast_col, "sum")
    )
    weekly = weekly[weekly["actual"] > 0]
    return float(((weekly["actual"] - weekly["forecast"]).abs() / weekly["actual"] * 100).mean())


def backtest(history, year, use_actual_weather=False):
    """Pretend it is 1 January of `year`: fit on the two years before it, forecast `year`. By default the forecast uses typical weather (the same recipe as the real 2026 forecast), so the error includes the weather surprises a real forecast would face. With use_actual_weather=True the true weather is supplied, which isolates model error. Returns one row per store with the weekly error and the bias in total sales."""
    earlier = history[history["date"] < f"{year}-01-01"]
    test = add_features(history[history["date"].dt.year == year]).copy()
    weather = typical_weather(earlier)
    test = attach_weather(test, weather)
    if use_actual_weather:
        test["temp"], test["p_wet"] = history.loc[test.index, "temp"], test["wet"].astype(float)
    test["t"] = (pd.Timestamp(f"{year}-01-01") - HISTORY_START).days / 365.25
    test["forecast"] = 0.0
    results = []
    for store in OLDER_STORES:
        model, train = fit_store_model(
            history, store, f"{year - 2}-01-01", True, train_end=f"{year}-01-01"
        )
        open_rows = test[(test["store_id"] == store) & (test["open"] == 1)]
        test.loc[open_rows.index, "forecast"] = predict_sales(model, train, open_rows)
        one = test[test["store_id"] == store]
        results.append(
            {
                "store_id": store,
                "year": year,
                "weekly_error": weekly_error(one),
                "bias": one["forecast"].sum() / one["total_sales"].sum() - 1,
            }
        )
    results.append(
        {
            "store_id": "All four",
            "year": year,
            "weekly_error": weekly_error(test[test["store_id"].isin(OLDER_STORES)]),
            "bias": np.nan,
        }
    )
    return pd.DataFrame(results)
