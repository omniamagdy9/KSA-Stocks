import glob
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Saudi Stock Prediction", page_icon="📈", layout="wide")

st.title("📈 Saudi Stock Price Forecast")
st.caption("Experimental ML forecasts from historical Tadawul prices. Educational use only.")

PRICE_LIMIT = 0.10  # Tadawul daily price limit (+/-10%)


# ------------------------------------------------------------------ load models
@st.cache_resource
def load_bundles():
    bundles = {}
    for path in glob.glob(os.path.join("models", "*.joblib")):
        b = joblib.load(path)
        bundles[(b["stock_code"], b["horizon"])] = b
    return bundles


def next_trading_dates(last_date, n):
    """The n-th next Sun-Thu date (Tadawul weekend = Fri/Sat). Public holidays ignored."""
    d, count = pd.Timestamp(last_date), 0
    while count < n:
        d += pd.Timedelta(days=1)
        if d.dayofweek not in (4, 5):
            count += 1
    return d


bundles = load_bundles()
if not bundles:
    st.error("No trained models found in ./models")
    st.stop()

# ------------------------------------------------------------------ sidebar
codes = sorted({code for code, _ in bundles})
label = {c: f"{c} - {next(b['stock_name'] for (k, _), b in bundles.items() if k == c)}" for c in codes}

st.sidebar.header("Prediction Settings")
code = st.sidebar.selectbox("Select Stock", codes, format_func=lambda c: label[c])
horizons = sorted(h for c, h in bundles if c == code)
horizon = st.sidebar.selectbox("Forecast Horizon (trading days)", horizons)
b = bundles[(code, horizon)]

# ------------------------------------------------------------------ forecast
# The model predicts a LOG-RETURN; convert it back to a price.
last_close = b["latest_price"]
max_move = horizon * np.log(1 + PRICE_LIMIT)            # cannot move more than the daily limit allows
pred_ret = float(np.clip(b["model"].predict(b["latest_features"])[0], -max_move, max_move))
q_lo, q_hi = b["band_quantiles"]
pred_price = last_close * np.exp(pred_ret)
band_low = last_close * np.exp(np.clip(pred_ret + q_lo, -max_move, max_move))
band_high = last_close * np.exp(np.clip(pred_ret + q_hi, -max_move, max_move))
target_date = next_trading_dates(b["latest_date"], horizon)

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Last close ({pd.Timestamp(b['latest_date']):%Y-%m-%d})", f"{last_close:,.2f} SAR")
c2.metric(f"Forecast ({target_date:%Y-%m-%d})", f"{pred_price:,.2f} SAR", f"{pred_ret * 100:+.2f}%")
c3.metric("Likely range (~80%)", f"{band_low:,.2f} - {band_high:,.2f}")
c4.metric("Selected model", b["model_name"])

if b["model_name"] == "Naive":
    st.info(
        "No ML model beat the naive baseline ('tomorrow = today') on validation data for this "
        "stock/horizon, so the forecast equals the last close. The range is still informative."
    )

# ------------------------------------------------------------------ chart
hist = b["history"].copy()
hist["date"] = pd.to_datetime(hist["date"])
chart = hist.set_index("date")[["close"]].rename(columns={"close": "Close"}).tail(120)
chart["Forecast"] = np.nan
chart.loc[chart.index[-1], "Forecast"] = last_close
chart.loc[target_date, "Forecast"] = pred_price
st.subheader("Recent prices and forecast")
st.line_chart(chart)

# ------------------------------------------------------------------ evaluation
st.subheader("Held-out test performance (data the model never saw)")
cols = {"Naive (tomorrow = today)": b["baseline_test_metrics"],
        f"Selected: {b['model_name']}": b["test_metrics"],
        f"Best ML candidate: {b['ml_name']}": b["ml_test_metrics"]}
table = pd.DataFrame(cols).T[["MAE", "RMSE", "MAPE", "DirAcc", "R2_OOS"]]
table.columns = ["MAE (SAR)", "RMSE (SAR)", "MAPE %", "Direction acc. %", "R2 vs naive"]
st.dataframe(table.round(3), width="stretch")
st.caption(
    "R2 vs naive > 0 means the model beat 'no change'. Direction accuracy near 50% means no usable "
    f"up/down signal. Range coverage on test: {b['band_coverage'] * 100:.0f}% (target 80%)."
)

st.warning(
    "This is an experimental statistical model, not financial advice. Daily stock prices are very "
    "hard to predict; always compare against the naive baseline shown above."
)
