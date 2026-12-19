"""Investigator engine: explains WHERE a metric changed and WHY.

1. Segment contribution (exact, sums to the total change)
   - additive metric (revenue, orders):  c_i = now_i - before_i
   - ratio metric (late rate, AOV):     change = mix effect + rate effect
         mix_i  = (share_now_i - share_before_i) * (rate_before_i - overall_before)
         rate_i = share_now_i * (rate_now_i - rate_before_i)
     "mix"  = the segment got bigger/smaller (composition changed)
     "rate" = the segment itself got better/worse

2. Which dimension explains it? -> "excess concentration"
     movement_share = share of the GROSS movement (sum of |c_i|) made by the top 1-3
                      segments moving in the anomaly's direction
     size_share     = how big those segments normally are
     score          = movement_share - size_share
   Surprise weighting: each candidate segment is also scored against ITS OWN
   history (robust z-score, same method as the Monitor). A segment that swings
   like this every week is discounted: weight = min(1, |z| / 3).
     score = sum over top segments of  weight_i * (movement_i - size_i)
   Gross, not net: when one segment drops while another naturally grows, the net
   change hides the drop (found by the evaluation harness: a -R$31k drop in one
   payment type was half-masked by +R$20k organic growth in another).
   If a drop is spread evenly over the business, every segment explains about its
   own size, so score ~ 0. If a 10% segment explains 90% of the drop, score = 0.8.
   (Same idea as Microsoft Research's "Adtributor" root-cause method, NSDI 2014,
   simplified so it can be explained in one sentence.)

   Below LOCALIZED_THRESHOLD no segment stands out: the verdict is "broad-based"
   (the whole business moved - a platform-wide or external cause), and the engine
   says so instead of inventing a weak root cause.

3. Hierarchy rule (Occam's razor): if a parent dimension (region) explains almost
   as well as its child (state), report the parent - the simpler story.

4. Drivers: revenue = orders x AOV is split exactly with logs; "related" drivers
   (late deliveries -> bad reviews) are checked for co-movement in the same week.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import detect
from .detect import WINDOW, score_series
from .semantic import Dataset

MAX_SEGMENTS = 3
MIN_SEGMENT_SHARE = 0.10      # a segment must make >= 10% of the movement to be named
PARENT_PREFERENCE = 0.90      # parent wins if it scores >= 90% of the child
LOCALIZED_THRESHOLD = 0.10    # below this, no segment stands out -> "broad-based" change
Z_REF = 3.0                   # a segment moving >= 3 robust std-devs gets full weight


@dataclass
class DimensionResult:
    dimension: str
    score: float
    explained_share: float
    size_share: float
    top: pd.DataFrame                 # top segments with their contribution
    table: pd.DataFrame = field(repr=False)


def baseline_weeks(ds: Dataset, week, window: int = WINDOW, metric: str | None = None) -> list:
    """The `window` normal weeks before `week` - the SAME baseline the Monitor uses:
    weeks the Monitor masked as anomalies for this metric are skipped (looking up to
    2x window back), so one incident never becomes the yardstick for the next."""
    week = pd.Timestamp(week)
    idx = ds.weeks.index(week)
    if idx < window:
        raise ValueError(f"Need {window} weeks of history before {week.date()}")
    skip = detect.masked_weeks(ds, metric, window) if metric else set()
    prior = [w for w in reversed(ds.weeks[max(0, idx - 2 * window):idx]) if w not in skip]
    chosen = prior[:window] if len(prior) >= window // 2 else list(reversed(ds.weeks[idx - window:idx]))
    return sorted(chosen)


def contributions(ds: Dataset, metric: str, dimension: str, week, window: int = WINDOW,
                  filters: dict | None = None) -> tuple[pd.DataFrame, float, float]:
    """Per-segment contribution to the change: current week vs baseline-week average."""
    m = ds.metrics[metric]
    base_w = baseline_weeks(ds, week, window, metric)
    now = ds.breakdown(metric, dimension, [pd.Timestamp(week)], filters)
    before = ds.breakdown(metric, dimension, base_w, filters)
    before[["num", "den"]] = before[["num", "den"]] / len(base_w)       # average week
    t = before.merge(now, on="segment", how="outer", suffixes=("_0", "_1")).fillna(0.0)

    if not m.is_ratio:
        t["before"], t["now"] = t["num_0"], t["num_1"]
        t["contribution"] = t["num_1"] - t["num_0"]
        t["size_share"] = t["num_0"] / max(t["num_0"].sum(), 1e-12)
        total_before, total_now = t["num_0"].sum(), t["num_1"].sum()
        t["mix"], t["rate"] = np.nan, np.nan
    else:
        D0, D1 = t["den_0"].sum(), t["den_1"].sum()
        V0 = t["num_0"].sum() / D0 if D0 else np.nan
        V1 = t["num_1"].sum() / D1 if D1 else np.nan
        s0 = t["den_0"] / D0 if D0 else 0.0
        s1 = t["den_1"] / D1 if D1 else 0.0
        r0 = (t["num_0"] / t["den_0"]).where(t["den_0"] > 0, V0)
        r1 = (t["num_1"] / t["den_1"]).where(t["den_1"] > 0, r0)
        t["before"], t["now"] = (t["num_0"] / t["den_0"]).where(t["den_0"] > 0), \
                                (t["num_1"] / t["den_1"]).where(t["den_1"] > 0)
        t["mix"] = (s1 - s0) * (r0 - V0)
        t["rate"] = s1 * (r1 - r0)
        t["contribution"] = t["mix"] + t["rate"]
        t["size_share"] = s0
        total_before, total_now = V0, V1

    delta = total_now - total_before
    gross = float(t["contribution"].abs().sum())
    t["explains"] = t["contribution"] / delta if abs(delta) > 1e-12 else 0.0      # net share (reported)
    t["movement_share"] = ((t["contribution"] * np.sign(delta)).clip(lower=0) / gross) if gross > 0 else 0.0
    t = t.sort_values("movement_share", ascending=False).reset_index(drop=True)
    return t, float(total_before), float(total_now)


def segment_surprise(ds: Dataset, metric: str, dimension: str, segment: str, week,
                     window: int = WINDOW) -> float:
    """Robust z-score of this week vs the segment's own recent history."""
    return segment_surprise_filtered(ds, metric, {dimension: segment}, week, window)


def segment_surprise_filtered(ds: Dataset, metric: str, filters: dict, week, window: int = WINDOW) -> float:
    """z-score of the segment this week vs its own history.
    A segment with NO history that suddenly matters (a brand-new product or seller)
    is maximally surprising: returns +/-inf instead of 'unknown'."""
    s = ds.series(metric, filters)
    i = ds.weeks.index(pd.Timestamp(week))
    sc = score_series(s["value"], window)
    z = sc["z"].to_numpy()[i]
    if np.isnan(z):
        now, hist = s["value"].iloc[i], s["value"].iloc[max(0, i - window):i]
        if pd.notna(now) and (hist.isna().all() or (hist.fillna(0) == 0).all()) and now != 0:
            return float("inf") if now > 0 else float("-inf")
        return 0.0
    return float(z)


def score_dimension(table: pd.DataFrame, ds: Dataset | None = None, metric: str | None = None,
                    dimension: str | None = None, week=None, window: int = WINDOW,
                    filters: dict | None = None,
                    max_segments: int = MAX_SEGMENTS) -> tuple[float, float, float, pd.DataFrame]:
    """Best surprise-weighted excess-concentration over the top 1..max_segments segments."""
    best = (0.0, 0.0, 0.0, table.head(0))
    cand = table[(table["movement_share"] >= MIN_SEGMENT_SHARE) & (table["segment"] != "Other")].copy()
    if ds is not None and len(cand):
        sign = np.sign(cand["contribution"].sum()) or 1.0
        cand = cand.head(max_segments + 2)
        zs = [segment_surprise(ds, metric, dimension, seg, week, window) if not filters else
              segment_surprise_filtered(ds, metric, {**filters, dimension: seg}, week, window)
              for seg in cand["segment"]]
        cand["surprise_z"] = zs
        cand["weight"] = [1.0 if np.isinf(z) and c * sign > 0 else
                          (0.0 if np.isinf(z) else min(1.0, max(0.0, z * sign) / Z_REF))
                          for z, c in zip(zs, cand["contribution"])]
    else:
        cand["surprise_z"], cand["weight"] = np.nan, 1.0
    # rank by weighted EXCESS (not raw movement): a huge segment that moved in line
    # with its size is not a root cause, however big its absolute movement.
    cand["excess"] = cand["weight"] * (cand["movement_share"] - cand["size_share"])
    cand = cand[cand["excess"] > 0].sort_values("excess", ascending=False)
    for k in range(1, min(max_segments, len(cand)) + 1):
        top = cand.head(k)
        explained = float(top["movement_share"].sum())
        size = float(top["size_share"].sum())
        score = float(top["excess"].sum())
        if score > best[0] + 0.02:            # a new segment must add real signal
            best = (score, explained, size, top)
    return best


def rank_dimensions(ds: Dataset, metric: str, week, filters: dict | None = None,
                    window: int = WINDOW, exclude: set | None = None) -> tuple[list[DimensionResult], float, float]:
    results, tb, tn = [], np.nan, np.nan
    for dim in ds.dimensions:
        if exclude and dim in exclude:
            continue
        table, tb, tn = contributions(ds, metric, dim, week, window, filters)
        score, explained, size, top = score_dimension(table, ds, metric, dim, week, window, filters)
        results.append(DimensionResult(dim, score, explained, size, top, table))
    results.sort(key=lambda r: r.score, reverse=True)

    # Occam's razor: prefer a parent dimension that explains almost as well.
    if results and ds.dimensions[results[0].dimension].parent:
        parent = ds.dimensions[results[0].dimension].parent
        p = next((r for r in results if r.dimension == parent), None)
        if p and p.score >= PARENT_PREFERENCE * results[0].score and len(p.top):
            results.remove(p)
            results.insert(0, p)
    return results, tb, tn


def driver_analysis(ds: Dataset, metric: str, week, window: int = WINDOW) -> list[dict]:
    """How the metric's drivers moved in the same week."""
    m = ds.metrics[metric]
    out = []
    week = pd.Timestamp(week)
    idx = ds.weeks.index(week)
    ident = m.drivers.get("identity", []) if m.drivers else []
    if ident:
        base_w = baseline_weeks(ds, week, window, metric)
        logs = {}
        for d in [metric] + ident:
            s = ds.series(d).set_index("week")["value"]
            logs[d] = np.log(s.loc[week]) - np.log(s.loc[base_w].mean())
        for d in ident:
            share = logs[d] / logs[metric] if abs(logs[metric]) > 1e-9 else np.nan
            out.append({"driver": d, "type": "identity", "change": float(np.expm1(logs[d])),
                        "share_of_change": float(share)})
    for d in (m.drivers.get("related", []) if m.drivers else []):
        s = ds.series(d)
        sc = score_series(s["value"], window)
        hist = pd.DataFrame({"a": ds.series(metric)["value"], "b": s["value"]}).iloc[: idx + 1].dropna()
        corr = float(hist["a"].corr(hist["b"])) if len(hist) > 5 else np.nan
        out.append({"driver": d, "type": "related", "actual": float(sc["actual"][idx]),
                    "expected": float(sc["expected"][idx]), "z": float(sc["z"][idx]),
                    "change": float(sc["rel_change"][idx]), "history_correlation": corr})
    return out


def investigate(ds: Dataset, metric: str, week, window: int = WINDOW, drill: bool = True) -> dict:
    """Full investigation: dimension ranking, top segments, drill-down, drivers."""
    week = pd.Timestamp(week)
    ranked, before, now = rank_dimensions(ds, metric, week, window=window)
    best = ranked[0]
    result = {
        "metric": metric, "metric_label": ds.metrics[metric].label,
        "week": str(week.date()), "baseline_weeks": window,
        "before": before, "now": now, "change": now - before,
        "rel_change": (now - before) / abs(before) if before else np.nan,
        "dimensions": [{"dimension": r.dimension, "label": ds.dimensions[r.dimension].label,
                        "score": round(r.score, 3), "explained_share": round(r.explained_share, 3),
                        "size_share": round(r.size_share, 3),
                        "segments": r.top["segment"].tolist()} for r in ranked],
        "den_now": _den_now(ds, metric, week),
        "verdict": "broad", "root_cause": None, "drill_down": None,
        "drivers": driver_analysis(ds, metric, week, window),
    }
    if best.score >= LOCALIZED_THRESHOLD and len(best.top):
        result["verdict"] = "localized"
        result["root_cause"] = {
            "dimension": best.dimension, "label": ds.dimensions[best.dimension].label,
            "score": best.score, "explained_share": best.explained_share, "size_share": best.size_share,
            "segments": _segments_records(best.top),
        }
        if drill:
            seg = best.top.iloc[0]["segment"]
            exclude = {best.dimension}
            parent = ds.dimensions[best.dimension].parent
            if parent:
                exclude.add(parent)
            exclude |= {k for k, d in ds.dimensions.items() if d.parent == best.dimension}
            sub, _, _ = rank_dimensions(ds, metric, week, {best.dimension: seg}, window, exclude)
            if sub and sub[0].score >= LOCALIZED_THRESHOLD and len(sub[0].top):
                result["drill_down"] = {
                    "within": {best.dimension: seg}, "dimension": sub[0].dimension,
                    "label": ds.dimensions[sub[0].dimension].label, "score": sub[0].score,
                    "segments": _segments_records(sub[0].top)}
    return result


def _den_now(ds: Dataset, metric: str, week) -> float | None:
    if not ds.metrics[metric].is_ratio:
        return None
    s = ds.series(metric).set_index("week")
    return float(s.loc[pd.Timestamp(week), "den"])


def _segments_records(top: pd.DataFrame) -> list[dict]:
    cols = ["segment", "before", "now", "contribution", "explains", "movement_share", "size_share",
            "surprise_z", "excess", "mix", "rate"]
    recs = top[cols].to_dict("records")
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in recs]
