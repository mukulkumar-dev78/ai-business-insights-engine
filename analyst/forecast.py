"""Forecaster: "what happens next if nothing changes?"

Damped-trend exponential smoothing (Holt). Chosen over Prophet/LSTMs because:
- 86 weekly points is too short for yearly seasonality or deep models,
- it runs in milliseconds on a CPU,
- a damped trend does not extrapolate growth forever (a classic forecasting
  competition winner for short business series).
Prediction interval: from the spread of in-sample one-step errors.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .semantic import Dataset


def forecast(ds: Dataset, metric: str, upto_week=None, horizon: int = 4) -> dict:
    s = ds.series(metric)
    if upto_week is not None:
        s = s[s["week"] <= pd.Timestamp(upto_week)]
    # a ratio is undefined in an empty week (e.g. shop closed): interpolate, keep the weekly grid
    y = s.set_index("week")["value"].astype(float).interpolate().bfill().ffill()
    y.index = pd.DatetimeIndex(y.index, freq="W-MON")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
    fc = fit.forecast(horizon)
    resid = (y - fit.fittedvalues).iloc[8:]
    sd = float(np.std(resid, ddof=1))
    steps = np.arange(1, horizon + 1)
    band = 1.28 * sd * np.sqrt(steps)              # ~80% interval, widening with horizon
    if ds.metrics[metric].format == "pct":
        lo, hi = np.clip(fc - band, 0, 1), np.clip(fc + band, 0, 1)
    else:
        lo, hi = np.maximum(fc - band, 0), fc + band
    return {
        "metric": metric,
        "history": [{"week": str(w.date()), "value": float(v)} for w, v in y.items()],
        "forecast": [{"week": str(w.date()), "value": float(v), "low": float(l), "high": float(h)}
                     for w, v, l, h in zip(fc.index, fc.values, lo, hi)],
        "next_total": float(fc.sum()),
        "method": "Damped-trend exponential smoothing, 80% interval",
    }
