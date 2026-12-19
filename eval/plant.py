"""Evaluation harness: plant known problems in REAL data, check the analyst finds them.

Why: most "AI analyst" demos never prove they are right. Here ground truth is
known because we injected it, so accuracy is measured, not claimed.

Scenario types (each on a random normal week, real data everywhere else):
  segment_drop   - X% of one segment's orders vanish        (revenue / orders)
  segment_late   - extra late deliveries in one segment      (late_rate)
  broad_drop     - X% of ALL orders vanish (no single cause) -> expect "broad"
Planting weeks avoid weeks already flagged as natural anomalies, so the only
big signal in that week is the planted one.

Honesty: DEV seeds were used to tune thresholds; the reported number uses the
TEST seed, which was never looked at during tuning.

Run:  python -m eval.plant --split test --n 40
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyst import detect, rootcause
from analyst.semantic import Dataset

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"dev": 7, "test": 2026}
PLANT_DIMS = ["customer_region", "customer_state", "product_category", "seller_state",
              "seller_id", "payment_type"]


def eligible_weeks(ds: Dataset) -> list:
    sc = detect.scan(ds, metrics=["revenue", "orders", "late_rate"])
    natural = set(sc.loc[sc["flag"], "week"])
    start = ds.min_history + 2
    return [w for w in ds.weeks[start:] if w not in natural]


def make_scenarios(ds: Dataset, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    weeks = eligible_weeks(ds)
    f = ds.frame
    kinds = rng.choice(["segment_drop", "segment_late", "broad_drop"], size=n, p=[0.5, 0.35, 0.15])
    out = []
    for i, kind in enumerate(kinds):
        week = pd.Timestamp(rng.choice(weeks))
        wk = f[f[ds.time_col] == week]
        sc = {"id": i, "kind": str(kind), "week": str(week.date())}
        if kind == "broad_drop":
            sc.update(metric="revenue", frac=float(rng.uniform(0.25, 0.5)), dimension=None, segment=None)
        else:
            # Pick a "local" segment (6-60% of the week's orders) and a strength, and keep
            # it only if the impact on the TOTAL is one an analyst would be asked about:
            # >= 12% of revenue, or >= +3 points of late-delivery rate.
            while True:
                dim = str(rng.choice(PLANT_DIMS))
                shares = wk[dim].astype(str).value_counts(normalize=True)
                cand = shares[(shares >= 0.06) & (shares <= 0.6)]
                if not len(cand):
                    continue
                seg = str(rng.choice(cand.index))
                share = float(shares[seg])
                frac = float(rng.uniform(0.5, 0.95))
                impact = share * frac
                if kind == "segment_drop" and impact >= 0.12:
                    break
                if kind == "segment_late" and impact * 0.9 >= 0.03:
                    break
            sc.update(metric="revenue" if kind == "segment_drop" else "late_rate",
                      dimension=dim, segment=seg, segment_share=round(share, 3),
                      impact_on_total=round(impact, 3), frac=frac)
        out.append(sc)
    return out


def apply(ds: Dataset, base: pd.DataFrame, sc: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed * 1000 + sc["id"])
    df = base.copy()
    in_week = df[ds.time_col] == pd.Timestamp(sc["week"])
    if sc["kind"] == "broad_drop":
        idx = df.index[in_week]
        drop = rng.choice(idx, size=int(len(idx) * sc["frac"]), replace=False)
        return df.drop(index=drop)
    in_seg = in_week & (df[sc["dimension"]].astype(str) == sc["segment"])
    if sc["kind"] == "segment_drop":
        idx = df.index[in_seg]
        drop = rng.choice(idx, size=int(len(idx) * sc["frac"]), replace=False)
        return df.drop(index=drop)
    # segment_late: flip on-time deliveries in the segment to late
    idx = df.index[in_seg & (df["is_late"] == False)]  # noqa: E712
    flip = rng.choice(idx, size=int(len(idx) * sc["frac"]), replace=False)
    df.loc[flip, "is_late"] = True
    return df


def judge(ds: Dataset, sc: dict, res: dict, flagged: bool) -> dict:
    rc = res.get("root_cause")
    if sc["kind"] == "broad_drop":
        top1 = top3 = res["verdict"] == "broad"
        named = None
    else:
        named = None if rc is None else [s["segment"] for s in rc["segments"]]
        same_dim = rc is not None and rc["dimension"] == sc["dimension"]
        # a correct answer one level up/down the hierarchy also counts (state <-> region)
        parent_ok = (rc is not None and ds.dimensions[sc["dimension"]].parent == rc["dimension"]
                     and ds.parent_of(sc["dimension"], sc["segment"]) in (named or []))
        top1 = bool(same_dim and named and named[0] == sc["segment"]) or bool(parent_ok and named[0] == ds.parent_of(sc["dimension"], sc["segment"]))
        top3 = bool(same_dim and sc["segment"] in named) or bool(parent_ok)
    return {"detected": bool(flagged), "top1": bool(top1), "top3": bool(top3),
            "verdict": res["verdict"], "found_dimension": None if rc is None else rc["dimension"],
            "found_segments": named}


def run(split: str, n: int, out: Path | None = None, verbose: bool = True) -> dict:
    seed = SEEDS[split]
    ds = Dataset("config/olist.yaml")
    base = ds.frame.copy()
    scenarios = make_scenarios(ds, n, seed)
    rows, t0 = [], time.time()
    for sc in scenarios:
        ds.load_frame(apply(ds, base, sc, seed))
        s = detect.scan(ds, metrics=[sc["metric"]])
        hit = s[(s["week"] == pd.Timestamp(sc["week"]))]
        flagged_total = bool(hit["flag"].iloc[0])
        deep = detect.deep_scan(ds, metrics=[sc["metric"]], week=sc["week"])
        if sc["kind"] == "broad_drop":
            flagged_deep = False
        else:
            ok = {sc["segment"]}
            parent = ds.parent_of(sc["dimension"], sc["segment"])
            if parent:
                ok.add(parent)
            flagged_deep = bool(len(deep)) and bool(deep["segment"].isin(ok).any())
        flagged = flagged_total or flagged_deep
        res = rootcause.investigate(ds, sc["metric"], sc["week"], drill=False)
        r = {**sc, **judge(ds, sc, res, flagged), "detected_total": flagged_total,
             "detected_deep": flagged_deep}
        rows.append(r)
        if verbose:
            mark = "OK " if r["top1"] else ("~  " if r["top3"] else "MISS")
            print(f"{mark} #{sc['id']:>2} {sc['kind']:<13} {sc['metric']:<9} {sc['week']} "
                  f"planted={sc['dimension']}:{sc['segment']} found={r['found_dimension']}:{r['found_segments']} "
                  f"detected={flagged}")
    ds.load_frame(base)
    # Alert load on the REAL data (nothing planted): how noisy would the Monitor be?
    weeks = eligible_weeks(ds)
    tot = detect.scan(ds)
    tot = tot[tot["week"].isin(weeks) & tot["flag"]]
    deep_all = detect.deep_scan(ds, weeks=weeks)
    df = pd.DataFrame(rows)
    summary = {
        "split": split, "seed": seed, "n": len(df), "seconds": round(time.time() - t0, 1),
        "detection_rate": round(df["detected"].mean(), 3),
        "root_cause_top1": round(df["top1"].mean(), 3),
        "root_cause_top3": round(df["top3"].mean(), 3),
        "detection_total_only": round(df["detected_total"].mean(), 3),
        "alerts_per_normal_week": {"total_kpis": round(len(tot) / len(weeks), 2),
                                   "deep_scan_segments": round(len(deep_all) / len(weeks), 2),
                                   "deep_scan_bad_only": round(int(deep_all["is_bad"].sum()) / len(weeks), 2) if len(deep_all) else 0.0},
        "by_kind": {k: {"n": int(len(g)), "detected": round(g["detected"].mean(), 3),
                        "top1": round(g["top1"].mean(), 3), "top3": round(g["top3"].mean(), 3)}
                    for k, g in df.groupby("kind")},
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "scenarios": rows}, indent=2, default=str),
                       encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SEEDS), default="dev")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    res = run(a.split, a.n, ROOT / "eval" / f"results_{a.split}.json")
    print(json.dumps(res, indent=2))
