"""Unit tests on a synthetic shop where the right answer is known by construction."""
import numpy as np
import pandas as pd
import pytest

from analyst import detect, rootcause
from analyst.agents import brief
from analyst.agents.pipeline import Analyst
from analyst.llm import LLM
from analyst.semantic import Dataset

CITIES = {"North": ["N1", "N2"], "South": ["S1", "S2"], "West": ["W1", "W2"]}
WEEKS = pd.date_range("2024-01-01", periods=20, freq="7D")
PLANT_WEEK = WEEKS[-1]


def make_frame(seed=0, drop_city=None, drop_all=None, late_city=None):
    rng = np.random.default_rng(seed)
    rows = []
    for w in WEEKS:
        for region, cities in CITIES.items():
            for city in cities:
                n = int(rng.normal(100, 5))
                for _ in range(n):
                    rows.append({"week": w, "region": region, "city": city,
                                 "channel": rng.choice(["app", "web"]),
                                 "revenue": float(rng.normal(50, 5)), "is_late": bool(rng.random() < 0.05)})
    df = pd.DataFrame(rows)
    pick = lambda idx, frac: rng.choice(idx, size=int(len(idx) * frac), replace=False)  # noqa: E731
    if drop_city:
        idx = df.index[(df["week"] == PLANT_WEEK) & (df["city"] == drop_city)]
        df = df.drop(index=pick(idx, 0.9))
    if drop_all:                                   # random rows across ALL cities -> truly uniform
        idx = df.index[df["week"] == PLANT_WEEK]
        df = df.drop(index=pick(idx, drop_all))
    if late_city:
        idx = df.index[(df["week"] == PLANT_WEEK) & (df["city"] == late_city)]
        df.loc[pick(idx, 0.8), "is_late"] = True
    return df


def toy(**kw):
    return Dataset("tests/toy.yaml", frame=make_frame(**kw))


class NoLLM(LLM):
    def __init__(self):
        super().__init__()
        self._client = None


# ---------------------------------------------------------------- semantic layer
def test_sql_sandbox_blocks_writes_and_files():
    ds = toy()
    assert ds.run_sql("select count(*) as n from fact")["n"][0] > 0
    for bad in ["drop table fact", "select 1; drop table fact",
                "select * from read_csv_auto('tests/toy.yaml')", "select * from 'tests/toy.yaml'"]:
        with pytest.raises(Exception):
            ds.run_sql(bad)


# ---------------------------------------------------------------- monitor
def test_spike_is_flagged_and_masked_but_level_shift_is_accepted():
    spike = pd.Series([100.0] * 12 + [200.0] + [100.0] * 5)
    sc = detect.score_series(spike + np.random.default_rng(1).normal(0, 2, 18))
    assert sc["z"][12] > 3 and sc["masked"][12]
    assert abs(sc["expected"][13] - 100) < 5            # the spike did not poison the baseline
    shift = pd.Series([100.0] * 10 + [150.0] * 10)
    sc = detect.score_series(shift)
    assert not sc["masked"][19]                         # after 3 weeks, 150 is the new normal


def test_monitor_flags_planted_drop():
    ds = toy(drop_city="S1")
    hid = detect.deep_scan(ds, metrics=["revenue"], week=PLANT_WEEK)
    assert "S1" in set(hid["segment"])


# ---------------------------------------------------------------- investigator
@pytest.mark.parametrize("metric", ["revenue", "aov", "late_rate"])
def test_contributions_sum_exactly_to_total_change(metric):
    ds = toy(drop_city="N2", late_city="W1")
    t, before, now = rootcause.contributions(ds, metric, "city", PLANT_WEEK)
    assert t["contribution"].sum() == pytest.approx(now - before, abs=1e-9)


def test_finds_planted_city():
    res = rootcause.investigate(toy(drop_city="S1"), "revenue", PLANT_WEEK)
    assert res["verdict"] == "localized"
    assert res["root_cause"]["dimension"] == "city"
    assert res["root_cause"]["segments"][0]["segment"] == "S1"


def test_finds_planted_late_deliveries():
    res = rootcause.investigate(toy(late_city="W2"), "late_rate", PLANT_WEEK)
    assert res["root_cause"]["segments"][0]["segment"] == "W2"


def test_uniform_drop_is_broad_not_invented():
    res = rootcause.investigate(toy(drop_all=0.4), "revenue", PLANT_WEEK)
    assert res["verdict"] == "broad" and res["root_cause"] is None
    orders = next(d for d in res["drivers"] if d["driver"] == "orders")
    assert orders["share_of_change"] > 0.8               # fewer orders, not smaller orders


# ---------------------------------------------------------------- guardrail + pipeline
def test_verifier_rejects_numbers_not_in_facts():
    allowed = brief.allowed_numbers({"before": "$1,234", "change": "-42%"})
    assert brief.unsupported_numbers("Revenue fell 42% from $1,234.", allowed) == []
    assert brief.unsupported_numbers("Revenue fell 57% to $9,999.", allowed) == ["57", "9,999"]


def test_full_pipeline_runs_offline():
    ds = toy(drop_city="S1")
    state = Analyst(ds, NoLLM()).run(PLANT_WEEK)
    assert state["verifier"]["passed"]
    assert "S1" in state["memo"]
    assert [t["agent"] for t in state["trace"]][:3] == ["Monitor", "Triage", "Investigator"]


def test_parallel_queries_do_not_collide():
    """The web app runs overlapping reruns in threads; they share one Dataset."""
    from concurrent.futures import ThreadPoolExecutor
    ds = toy()
    expected = ds.series("revenue")["value"].sum()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: (ds.series("revenue")["value"].sum(),
                                           len(ds.run_sql("SELECT * FROM fact LIMIT 5"))), range(16)))
    assert all(abs(r - expected) < 1e-6 and n == 5 for r, n in results)
    with pytest.raises(Exception):   # the sandbox stays sandboxed through per-thread cursors
        ds.run_sql("SELECT * FROM read_csv_auto('tests/toy.yaml')")
