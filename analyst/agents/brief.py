"""Turns engine output into a 'fact sheet' the LLM may use - and nothing else.

Every number is pre-formatted here, so the Writer copies numbers instead of
computing them, and the Verifier can check every number in the memo against
this fact sheet (hallucination guard).
"""
from __future__ import annotations

import json
import re

import pandas as pd

from ..semantic import Dataset


def pct(x: float | None, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    if not signed and 0 <= x < 0.005:
        return "<1%"
    return f"{x * 100:+.0f}%" if signed else f"{x * 100:.0f}%"


def pts(x: float) -> str:
    return f"{x * 100:+.1f} pts"


def investigation_facts(ds: Dataset, inv: dict, fc: dict | None = None) -> dict:
    m = ds.metrics[inv["metric"]]
    f = {
        "metric": m.label,
        "week_of": inv["week"],
        "baseline": f"average of the previous {inv['baseline_weeks']} weeks",
        "before": ds.fmt(inv["metric"], inv["before"]),
        "now": ds.fmt(inv["metric"], inv["now"]),
        "change": pts(inv["change"]) if m.format == "pct" else pct(inv["rel_change"]),
        "direction": "better" if (inv["change"] > 0) == m.higher_is_better else "worse",
        "verdict": ("LOCALIZED: a specific segment explains it" if inv["verdict"] == "localized"
                    else "BROAD-BASED: no segment stands out; the whole business moved"),
    }
    if not m.is_ratio:
        f["absolute_change_this_week"] = ds.fmt(inv["metric"], inv["change"])
    rc = inv.get("root_cause")
    if rc:
        f["root_cause"] = {
            "dimension": rc["label"],
            "segments": [_seg(ds, inv["metric"], s) for s in rc["segments"]],
            "together_they_make": pct(rc["explained_share"], signed=False) + " of the movement",
            "while_normally_being": pct(rc["size_share"], signed=False) + " of the business",
        }
    dd = inv.get("drill_down")
    if dd:
        (dk, dv), = dd["within"].items()
        f["drill_down"] = {"within": f"{ds.dimensions[dk].label} = {dv}", "dimension": dd["label"],
                           "segments": [_seg(ds, inv["metric"], s) for s in dd["segments"]]}
    drivers = []
    for d in inv.get("drivers", []):
        dm = ds.metrics[d["driver"]]
        if d["type"] == "identity":
            drivers.append(f"{dm.label}: {pct(d['change'])} (accounts for {pct(d['share_of_change'], False)} of the change)")
        else:
            ch = pts(d["actual"] - d["expected"]) if dm.format == "pct" else pct(d["change"])
            drivers.append(f"{dm.label}: {ds.fmt(d['driver'], d['expected'])} -> {ds.fmt(d['driver'], d['actual'])} "
                           f"({ch}); historically moves with {m.label} (correlation {d['history_correlation']:.2f})")
    if drivers:
        f["drivers"] = drivers
    if m.format == "pct" and inv.get("den_now") and m.denominator_unit:
        # only when the denominator is a count (e.g. delivered orders), never for money
        n = abs(inv["change"]) * inv["den_now"]
        f["size_in_counts"] = (f"about {n:,.0f} {'more' if inv['change'] > 0 else 'fewer'} "
                               f"{m.denominator_unit} counted in '{m.label}' than at the normal rate")
    if fc:
        f["forecast_next_4_weeks"] = [f"{p['week']}: {ds.fmt(inv['metric'], p['value'])} "
                                      f"(range {ds.fmt(inv['metric'], p['low'])} to {ds.fmt(inv['metric'], p['high'])})"
                                      for p in fc["forecast"]]
    return f


def _seg(ds: Dataset, metric: str, s: dict) -> dict:
    before = "none (new this week)" if s["before"] is None or pd.isna(s["before"]) else ds.fmt(metric, s["before"])
    out = {"segment": s["segment"], "before": before, "now": ds.fmt(metric, s["now"]),
           "share_of_movement": pct(s["movement_share"], signed=False),
           "normal_size": pct(s["size_share"], signed=False)}
    if s.get("mix") is not None and s.get("rate") is not None:
        out["cause_type"] = ("the segment itself got worse/better (rate effect)"
                             if abs(s["rate"]) >= abs(s["mix"]) else
                             "the segment's share of orders changed (mix effect)")
    return out


# ------------------------------------------------------------ hallucination guard
NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")


def _norm(tok: str) -> str:
    tok = tok.replace(",", "").lstrip("+-")
    if "." in tok:
        tok = tok.rstrip("0").rstrip(".")
    return tok


def allowed_numbers(*objs) -> set[str]:
    text = " ".join(json.dumps(o, default=str, ensure_ascii=False) for o in objs)
    return {_norm(t) for t in NUM.findall(text)}


def unsupported_numbers(text: str, allowed: set[str]) -> list[str]:
    """Numbers in `text` that do not appear in the fact sheet.

    Tiny integers (counts like "3 actions", "top 2") and list numbering are allowed.
    """
    bad = []
    for tok in NUM.findall(text):
        n = _norm(tok)
        if n in allowed:
            continue
        if n.isdigit() and int(n) <= 12:
            continue
        bad.append(tok)
    return sorted(set(bad))
