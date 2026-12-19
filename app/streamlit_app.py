"""Autonomous AI Analyst - Streamlit app.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst import detect  # noqa: E402
from analyst.agents.pipeline import Analyst  # noqa: E402
from analyst.agents.qa import QA  # noqa: E402
from analyst.llm import LLM  # noqa: E402
from analyst.semantic import Dataset  # noqa: E402

# ---- palette (validated reference palette, light mode) ----
BLUE, BLUE_BAND, GRAY, GRID = "#257de0", "rgba(37,125,224,0.15)", "#8a8a8a", "#e7e7e7"
BAD, GOOD, INK, INK2 = "#dc3c3d", "#0aac23", "#191919", "#666666"
DATASETS = {"Online marketplace (Olist, Brazil)": "config/olist.yaml",
            "Online gift retailer (UCI, UK)": "config/uci_retail.yaml"}
DEMO_DIR = ROOT / "data" / "demo_runs"
FEATURED = {  # real incidents found by the analyst - good starting points for a demo
    "config/olist.yaml": {"2017-08-28": "one new seller lifts revenue",
                          "2017-11-20": "Black Friday: late deliveries",
                          "2018-02-26": "late-delivery spike",
                          "2018-05-21": "revenue -42%, broad-based"},
    "config/uci_retail.yaml": {"2011-01-17": "one giant cancelled order"},
}

st.set_page_config(page_title="Autonomous AI Analyst", page_icon="🕵️", layout="wide")


# ------------------------------------------------------------------ cached state
@st.cache_resource(show_spinner="Loading data...")
def load_dataset(cfg: str) -> Dataset:
    return Dataset(cfg)


@st.cache_data(show_spinner=False)
def kpi_scan(cfg: str) -> pd.DataFrame:
    return detect.scan(load_dataset(cfg))


@st.cache_data(show_spinner="Deep scan: checking every segment...")
def hidden_scan(cfg: str, week: str) -> pd.DataFrame:
    ds = load_dataset(cfg)
    d = detect.deep_scan(ds, week=week)
    return d[d["is_bad"]] if len(d) else d


@st.cache_data(show_spinner=False)
def run_analyst(cfg: str, week: str, use_llm: bool) -> dict:
    llm = LLM()
    if not use_llm:
        llm._client = None                 # statistics + template only (fast, no API calls)
    state = Analyst(load_dataset(cfg), llm).run(week)
    return json.loads(json.dumps(state, default=str))


def demo_run(cfg: str, week: str) -> dict | None:
    f = DEMO_DIR / f"{Path(cfg).stem}_{week}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def chart_layout(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
                      font=dict(color=INK2), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK2)))
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False)
    return fig


def tick_format(ds: Dataset, metric: str) -> dict:
    f = ds.metrics[metric].format
    return {"pct": dict(tickformat=".0%"), "money": dict(tickprefix=ds.currency, tickformat=",.0f"),
            "int": dict(tickformat=",.0f")}.get(f, dict(tickformat=",.1f"))


# ------------------------------------------------------------------ sidebar
llm = LLM()
with st.sidebar:
    st.markdown("## 🕵️ Autonomous AI Analyst")
    ds_name = st.selectbox("Business dataset", list(DATASETS))
    cfg = DATASETS[ds_name]
    ds = load_dataset(cfg)
    scan = kpi_scan(cfg)
    bad_weeks = set(scan.loc[scan["flag"] & scan["is_bad"], "week"])
    weeks = list(reversed(ds.weeks[ds.min_history:]))
    featured = FEATURED.get(cfg, {})
    pick = st.radio("Featured weeks", ["(choose any week below)"] + list(featured),
                    format_func=lambda k: k if k not in featured else f"{k} - {featured[k]}")
    default_idx = weeks.index(pd.Timestamp(pick)) if pick in featured else 0
    week_ts = st.selectbox("Week (Monday start)", weeks, index=default_idx,
                           format_func=lambda w: f"{w.date()}  {'⚠️' if w in bad_weeks else ''}")
    week = str(pd.Timestamp(week_ts).date())
    st.caption("⚠️ = the Monitor found a problem that week")
    st.divider()
    if llm.available:
        st.success(f"AI: live ({llm.provider} / {llm.model})", icon="✅")
    else:
        st.info("AI: offline mode - the statistics run live; memos use saved AI output or a template. "
                "Add LLM_API_KEY to enable live AI.", icon="ℹ️")
    st.caption(f"Data: {ds.name}. {len(ds.frame):,} rows, {len(ds.weeks)} weeks "
               f"({ds.weeks[0].date()} to {ds.weeks[-1].date()}).")

st.title("Autonomous AI Analyst")
st.markdown("**Finds what changed in the business, why it changed, and what to do about it - "
            "in seconds instead of an analyst's day.**")

tab_mon, tab_inv, tab_ask, tab_proof, tab_how = st.tabs(
    ["📊 Monitor", "🕵️ Investigate", "💬 Ask the analyst", "✅ Proof it works", "⚙️ How it works"])

# ------------------------------------------------------------------ Monitor
with tab_mon:
    wk = scan[scan["week"] == pd.Timestamp(week)].set_index("metric")
    cols = st.columns(len(ds.watch))
    for col, key in zip(cols, ds.watch):
        m, r = ds.metrics[key], wk.loc[key]
        delta = r["actual"] - r["expected"] if pd.notna(r["expected"]) else None
        dtxt = None
        if delta is not None:
            dtxt = (f"{delta * 100:+.1f} pts vs normal" if m.format == "pct"
                    else f"{r['rel_change'] * 100:+.0f}% vs normal")
        label = m.label + ("  ⚠️" if r["flag"] and r["is_bad"] else ("  ⬆️" if r["flag"] else ""))
        col.metric(label, ds.fmt(key, r["actual"]), dtxt,
                   delta_color="normal" if m.higher_is_better else "inverse")

    left, right = st.columns([3, 2])
    with left:
        metric = st.selectbox("Metric", ds.watch, format_func=lambda k: ds.metrics[k].label)
        s = scan[scan["metric"] == metric]
        fig = go.Figure()
        fig.add_scatter(x=s["week"], y=s["expected"], name="Normal (baseline)", mode="lines",
                        line=dict(color=GRAY, width=2, dash="dot"))
        fig.add_scatter(x=s["week"], y=s["actual"], name="Actual", mode="lines",
                        line=dict(color=BLUE, width=2))
        for bad, color, name in [(True, BAD, "⚠ Bad anomaly"), (False, GOOD, "▲ Good anomaly")]:
            a = s[s["flag"] & (s["is_bad"] == bad)]
            fig.add_scatter(x=a["week"], y=a["actual"], name=name, mode="markers",
                            marker=dict(color=color, size=10, line=dict(color="white", width=2),
                                        symbol="triangle-down" if bad else "triangle-up"))
        fig.add_vline(x=pd.Timestamp(week), line=dict(color=INK2, width=1, dash="dash"))
        fig.update_yaxes(**tick_format(ds, metric))
        st.plotly_chart(chart_layout(fig, title=f"{ds.metrics[metric].label} - weekly"), width="stretch")
    with right:
        st.markdown(f"**Hidden problems in the week of {week}**")
        st.caption("Deep scan: every segment vs its own history. Catches problems that the totals hide.")
        hid = hidden_scan(cfg, week)
        if len(hid):
            view = pd.DataFrame({
                "Metric": [ds.metrics[k].label for k in hid["metric"]],
                "Where": [f"{ds.dimensions[d].label}: {sg}" for d, sg in zip(hid["dimension"], hid["segment"])],
                "Normal": [ds.fmt(k, v) for k, v in zip(hid["metric"], hid["expected"])],
                "Now": [ds.fmt(k, v) for k, v in zip(hid["metric"], hid["actual"])],
            }).head(10)
            st.dataframe(view, hide_index=True, width="stretch")
        else:
            st.success("No hidden segment problems this week.", icon="✅")

# ------------------------------------------------------------------ Investigate
with tab_inv:
    st.markdown(f"### Weekly investigation - week of {week}")
    st.caption("Seven agents: Monitor → Triage → Investigator → Forecaster → Advisor → Writer → Verifier.")
    saved = demo_run(cfg, week)
    b1, b2 = st.columns([1, 3])
    go_btn = b1.button("▶ Run the AI analyst", type="primary")
    live_btn = b2.button("↻ Re-run live with AI", disabled=not (saved and llm.available),
                         help="Featured weeks show a saved AI run instantly; this re-runs every agent live.")
    if live_btn:
        st.session_state["ran_for"] = (cfg, week, "live")
    elif go_btn:
        st.session_state["ran_for"] = (cfg, week, "saved" if saved else ("live" if llm.available else "offline"))
    ran = st.session_state.get("ran_for")
    if ran and ran[:2] == (cfg, week):
        mode = ran[2]
        if mode == "live":
            with st.spinner("Agents at work with live AI (free tier: usually 30-90 seconds)..."):
                state = run_analyst(cfg, week, True)
        else:
            with st.spinner("Agents at work..."):
                state = run_analyst(cfg, week, False)
            if mode == "saved" and state.get("focus"):
                state["memo"] = saved["memo"]
                state["memo_source"] = f"saved live AI run ({saved.get('model')}, {saved.get('generated_on')})"
                state["trace"] = saved.get("trace", state["trace"])
                state["verifier"] = saved.get("verifier", state.get("verifier"))

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**Agent trace**")
            for t in state["trace"]:
                badge = "🧠 LLM" if t["llm"] else "🔢 stats"
                st.markdown(f"**{t['agent']}** · {badge} · {t['seconds']}s  \n<span style='color:{INK2}'>"
                            f"{t['detail']}</span>", unsafe_allow_html=True)
            v = state.get("verifier", {})
            if v and v.get("passed"):
                st.success("Verifier: every number in the memo is traced to the data.", icon="🛡️")
            elif v:
                st.warning(f"Verifier flagged: {v.get('unsupported')}")
        with c2:
            with st.container(border=True):
                st.markdown(state["memo"])
                st.caption(f"Memo source: {state.get('memo_source')}")

        for inv in state.get("investigations", []) or []:
            key = inv["metric"]
            with st.expander(f"Evidence: {inv['metric_label']}", expanded=False):
                e1, e2 = st.columns(2)
                rc = inv.get("root_cause")
                with e1:
                    if rc:
                        segs = rc["segments"]
                        names = [s["segment"][:28] for s in segs]
                        fig = go.Figure()
                        fig.add_bar(y=names, x=[s["movement_share"] for s in segs], name="Share of the change",
                                    orientation="h", marker=dict(color=BLUE, cornerradius=4))
                        fig.add_bar(y=names, x=[s["size_share"] for s in segs], name="Normal share of business",
                                    orientation="h", marker=dict(color=GRAY, cornerradius=4))
                        fig.update_xaxes(tickformat=".0%", range=[0, 1])
                        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.1)
                        st.plotly_chart(chart_layout(fig, 260, f"Root cause: {rc['label']}"),
                                        width="stretch")
                        st.caption("A root cause makes far more of the change (blue) than its normal size (gray).")
                    else:
                        st.info("Broad-based: no segment explains this change more than its normal size. "
                                "The whole business moved - look for platform-wide or external causes.")
                    for d in inv.get("drivers", []):
                        if d["type"] == "identity":
                            st.markdown(f"- {ds.metrics[d['driver']].label}: **{d['change'] * 100:+.0f}%**")
                with e2:
                    fc = inv.get("forecast")
                    if fc:
                        h = pd.DataFrame(fc["history"]).tail(20)
                        f = pd.DataFrame(fc["forecast"])
                        fig = go.Figure()
                        fig.add_scatter(x=list(f["week"]) + list(f["week"])[::-1],
                                        y=list(f["high"]) + list(f["low"])[::-1], fill="toself",
                                        fillcolor=BLUE_BAND, line=dict(width=0), name="80% range",
                                        hoverinfo="skip")
                        fig.add_scatter(x=h["week"], y=h["value"], name="Actual", line=dict(color=BLUE, width=2))
                        fig.add_scatter(x=f["week"], y=f["value"], name="Forecast",
                                        line=dict(color=BLUE, width=2, dash="dash"))
                        fig.update_yaxes(**tick_format(ds, key))
                        st.plotly_chart(chart_layout(fig, 260, "Next 4 weeks if nothing changes"),
                                        width="stretch")

# ------------------------------------------------------------------ Ask
with tab_ask:
    st.markdown("### Ask the analyst")
    st.caption("The AI chooses tools (trend, breakdown, investigation, sandboxed read-only SQL). "
               "Every answer shows the tool calls behind it.")
    if not llm.available:
        st.info("Live AI is off (no API key), so Ask is disabled. Everything else works.", icon="ℹ️")
    hist_key = f"chat_{cfg}"
    st.session_state.setdefault(hist_key, [])
    examples = ["Why did revenue drop in the week of 2018-05-21?",
                "Which 5 product categories have the highest late delivery rate in 2018?",
                "How did the bad review rate in RJ change over the last 8 weeks?"]
    ex_cols = st.columns(len(examples))
    clicked = None
    for c, q in zip(ex_cols, examples):
        if c.button(q, disabled=not llm.available, width="stretch"):
            clicked = q
    for turn in st.session_state[hist_key]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("steps"):
                with st.expander(f"How I answered ({len(turn['steps'])} tool call(s))"):
                    st.json(turn["steps"])
    question = st.chat_input("Ask about the business...", disabled=not llm.available) or clicked
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Thinking with tools..."):
            past = [{"role": t["role"], "content": t["content"]} for t in st.session_state[hist_key][-6:]]
            res = QA(ds, llm).ask(question, past)
            st.markdown(res["answer"])
            if res["steps"]:
                with st.expander(f"How I answered ({len(res['steps'])} tool call(s))"):
                    st.json(res["steps"])
        st.session_state[hist_key] += [{"role": "user", "content": question},
                                       {"role": "assistant", "content": res["answer"], "steps": res["steps"]}]

# ------------------------------------------------------------------ Proof
with tab_proof:
    st.markdown("### Does it actually find the right cause? Measured, not claimed.")
    st.markdown(
        "We **plant known problems into the real data** - e.g. make 70% of one payment type's orders vanish "
        "in a random week, or make one state's deliveries late - then check whether the analyst finds "
        "exactly that cause. Thresholds were tuned on a *dev* set of scenarios; the numbers below come from a "
        "separate *test* set that was never used for tuning.")
    res_file = ROOT / "eval" / "results_test.json"
    if res_file.exists():
        r = json.loads(res_file.read_text(encoding="utf-8"))
        sm = r["summary"]
        a, b, c, d = st.columns(4)
        a.metric("Root cause correct (top-1)", f"{sm['root_cause_top1']:.0%}")
        b.metric("Problems detected", f"{sm['detection_rate']:.0%}",
                 f"totals alone: {sm['detection_total_only']:.0%}", delta_color="off")
        c.metric("Test scenarios", sm["n"])
        d.metric("False alarms / normal week", sm["alerts_per_normal_week"]["deep_scan_bad_only"])
        kinds = {"segment_drop": "One segment loses 50-95% of its orders",
                 "segment_late": "One segment's deliveries turn late",
                 "broad_drop": "Whole business drops (should say 'broad')"}
        st.dataframe(pd.DataFrame([{"Scenario": kinds.get(k, k), "n": v["n"], "Detected": f"{v['detected']:.0%}",
                                    "Root cause correct": f"{v['top1']:.0%}"} for k, v in sm["by_kind"].items()]),
                     hide_index=True, width="stretch")
        with st.expander("All test scenarios"):
            sc = pd.DataFrame(r["scenarios"])
            st.dataframe(sc[["id", "kind", "week", "dimension", "segment", "found_dimension", "found_segments",
                             "detected", "top1"]], hide_index=True, width="stretch")
    else:
        st.warning("Run `python -m eval.plant --split test` to produce the evaluation.")

# ------------------------------------------------------------------ How it works
with tab_how:
    st.markdown("### Architecture")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
      data [label="Business data\\n+ YAML semantic layer", fillcolor="#efefef"];
      mon [label="Monitor\\nrobust z-score + deep scan", fillcolor="#cce3fd"];
      tri [label="Triage\\n(LLM)", fillcolor="#fde2d3"];
      inv [label="Investigator\\nmix/rate + excess concentration", fillcolor="#cce3fd"];
      fc  [label="Forecaster\\ndamped exp. smoothing", fillcolor="#cce3fd"];
      adv [label="Advisor\\n(LLM)", fillcolor="#fde2d3"];
      wr  [label="Writer\\n(LLM)", fillcolor="#fde2d3"];
      ver [label="Verifier\\nno unsupported numbers", fillcolor="#d5f5df"];
      data -> mon -> tri -> inv -> fc -> adv -> wr -> ver; ver -> wr [label=" retry", style=dashed];
      tri -> wr [label=" all clear", style=dashed]; }""")
    st.caption("Blue = deterministic statistics · Orange = LLM reasoning/writing · Green = guardrail")
    st.markdown("""
- **The LLM never computes numbers.** Statistics run in Python/DuckDB; the LLM plans, explains and writes from a fact sheet. A Verifier rejects any memo containing a number that is not in the fact sheet.
- **Domain-agnostic.** All business knowledge lives in one YAML file (metrics as `SUM(numerator)/SUM(denominator)`, dimensions, hierarchy). The same code runs on two unrelated businesses - switch datasets in the sidebar.
- **Honest "I don't know".** If no segment stands out, the verdict is *broad-based* instead of an invented root cause.
- **Safe SQL.** Agent-written SQL runs in a sandboxed DuckDB connection with file access disabled.
- **Works offline.** Every LLM agent has a deterministic fallback, so the app never breaks on a rate limit.
""")
