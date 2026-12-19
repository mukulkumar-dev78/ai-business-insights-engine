"""Monitor engine: finds weeks where a KPI moved more than normal noise.

Method: robust z-score against a trailing baseline.
  expected = median of the previous `window` weeks
  scale    = 1.4826 * MAD of those weeks (a robust std-dev), floored at
             `min_rel_scale` x expected so a very quiet history cannot make
             tiny moves look dramatic.
  z        = (actual - expected) / scale
A week is flagged when |z| >= z_threshold AND the relative move >= min_rel_change.
Median/MAD instead of mean/std: one past spike does not poison the baseline.
Anomaly masking: once a week is flagged, later baselines use its EXPECTED value,
not its actual one - otherwise a big incident inflates the "normal noise" and
hides the next incident (we found exactly this bug with the evaluation harness).
But if a move lasts LEVEL_SHIFT_WEEKS in a row it is a level shift (e.g. fast
growth), so the baseline accepts it - otherwise a growing business would look
like a never-ending anomaly.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .semantic import Dataset

WINDOW = 8
Z_THRESHOLD = 3.0
MIN_REL_CHANGE = 0.10
MIN_REL_SCALE = 0.03
LEVEL_SHIFT_WEEKS = 3     # this many flagged weeks in a row = a new normal, not a spike


def _median(xs: list) -> float:
    """Median of a short list. Pure Python: ~50x faster than np.median for 8 values."""
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def score_series(values: pd.Series, window: int = WINDOW, z_threshold: float = Z_THRESHOLD,
                 min_rel_change: float = MIN_REL_CHANGE, min_abs_change: float = 0.0) -> pd.DataFrame:
    vals = [float(v) for v in values.to_numpy(dtype=float)]
    n = len(vals)
    clean = list(vals)                     # history with flagged weeks masked
    expected = [math.nan] * n
    scale = [math.nan] * n
    streak, last_sign = 0, 0.0
    for t in range(window, n):
        hist = [h for h in clean[t - window:t] if h == h]          # drop NaN
        if len(hist) < window // 2:
            continue
        med = _median(hist)
        mad = _median([abs(h - med) for h in hist]) * 1.4826
        sc = max(mad, MIN_REL_SCALE * abs(med), 1e-9)
        expected[t], scale[t] = med, sc
        v = vals[t]
        if v == v:
            z_t = (v - med) / sc
            rel_t = (v - med) / abs(med) if abs(med) > 1e-12 else 0.0
            if abs(z_t) >= z_threshold and abs(rel_t) >= min_rel_change and abs(v - med) >= min_abs_change:
                sign = 1.0 if z_t > 0 else -1.0
                streak = streak + 1 if sign == last_sign else 1
                last_sign = sign
                if streak < LEVEL_SHIFT_WEEKS:
                    clean[t] = med                       # a spike: keep it out of the baseline
                else:                                    # a sustained shift: accept the new normal
                    clean[t - streak + 1:t + 1] = vals[t - streak + 1:t + 1]
            else:
                streak, last_sign = 0, 0.0
    vals_a, exp_a, sc_a = np.array(vals), np.array(expected), np.array(scale)
    z = (vals_a - exp_a) / sc_a
    rel = (vals_a - exp_a) / np.where(np.abs(exp_a) > 1e-12, np.abs(exp_a), np.nan)
    return pd.DataFrame({"actual": vals_a, "expected": exp_a, "z": z, "rel_change": rel,
                         "masked": np.array(clean) != vals_a})


def scan(ds: Dataset, metrics: list[str] | None = None, window: int = WINDOW,
         z_threshold: float = Z_THRESHOLD, min_rel_change: float = MIN_REL_CHANGE) -> pd.DataFrame:
    """Score every (metric, week). Returns one row per metric-week."""
    rows = []
    for key in metrics or ds.watch:
        m = ds.metrics[key]
        s = ds.series(key)
        sc = score_series(s["value"], window, z_threshold, min_rel_change, m.min_abs_change)
        sc.insert(0, "week", s["week"])
        sc.insert(0, "metric", key)
        sc["flag"] = ((sc["z"].abs() >= z_threshold) & (sc["rel_change"].abs() >= min_rel_change)
                      & ((sc["actual"] - sc["expected"]).abs() >= m.min_abs_change))
        went_up = sc["z"] > 0
        sc["direction"] = np.where(went_up, "up", "down")
        sc["is_bad"] = np.where(m.higher_is_better, ~went_up, went_up)
        rows.append(sc)
    return pd.concat(rows, ignore_index=True)


def masked_weeks(ds: Dataset, metric: str, window: int = WINDOW) -> set:
    """Weeks the Monitor treats as anomalies (kept out of baselines) for this metric."""
    m = ds.metrics[metric]
    s = ds.series(metric)
    sc = score_series(s["value"], window, min_abs_change=m.min_abs_change)
    return set(s.loc[sc["masked"].to_numpy(), "week"])


def alerts(ds: Dataset, week=None, **kw) -> pd.DataFrame:
    """Flagged metrics for one week (default: latest week), worst first."""
    sc = scan(ds, **kw)
    week = pd.Timestamp(week) if week is not None else sc["week"].max()
    out = sc[(sc["week"] == week) & sc["flag"]].copy()
    out["severity"] = out["z"].abs()
    return out.sort_values(["is_bad", "severity"], ascending=[False, False]).reset_index(drop=True)


# --------------------------------------------------------------------- deep scan
MATERIALITY = 0.03        # a segment move must shift the TOTAL by >= 3% (or 1 point for rates)


def deep_scan(ds: Dataset, metrics: list[str] | None = None, week=None,
              z_threshold: float = Z_THRESHOLD, weeks: list | None = None) -> pd.DataFrame:
    """Find problems hidden inside the totals: scan every segment of every dimension.

    A segment is reported when it is anomalous against its OWN history and the move
    is material for the business (shifts the total by >= MATERIALITY).
    Parent/child duplicates (region + its state) are both kept; the Investigator
    decides which level tells the story.
    """
    rows = []
    if weeks is None:
        weeks = [pd.Timestamp(week)] if week is not None else ds.weeks[-1:]
    weeks = [pd.Timestamp(w) for w in weeks]
    for key in metrics or ds.watch:
        m = ds.metrics[key]
        tot = ds.series(key)
        for dim in ds.dimensions:
            num, den = ds.panel(key, dim)                    # weeks x segments, one query
            for seg in num.columns:
                if seg == "Other":
                    continue
                value = num[seg] / den[seg].where(den[seg] > 0) if m.is_ratio else num[seg]
                sc = score_series(value.reset_index(drop=True), z_threshold=z_threshold)
                for w in weeks:
                    i = ds.weeks.index(w)
                    z, act, exp = sc["z"][i], sc["actual"][i], sc["expected"][i]
                    if np.isnan(z) or abs(z) < z_threshold:
                        continue
                    if m.is_ratio:
                        tot_den = tot["den"][i]
                        share = den[seg].iloc[i] / tot_den if tot_den else 0.0
                        impact = share * (act - exp)          # how far it moved the total
                        big_enough = abs(act - exp) / max(abs(exp), 1e-9) >= 0.25
                        if m.format == "pct":                 # rates: >= 1 point on the total
                            material = abs(impact) >= 0.01 and big_enough
                        else:                                 # averages: >= 3% of the total
                            exp_total = float(np.nanmedian(tot["value"].iloc[max(0, i - WINDOW):i]))
                            impact = impact / exp_total if exp_total else 0.0
                            material = abs(impact) >= MATERIALITY and big_enough
                    else:
                        exp_total = float(np.nanmedian(tot["value"].iloc[max(0, i - WINDOW):i]))
                        impact = (act - exp) / exp_total if exp_total else 0.0
                        material = abs(impact) >= MATERIALITY
                    if material:
                        rows.append({"metric": key, "week": w, "dimension": dim, "segment": seg,
                                     "actual": act, "expected": exp, "z": z, "impact_on_total": impact,
                                     "is_bad": bool((z > 0) != m.higher_is_better)})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("impact_on_total", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return out
