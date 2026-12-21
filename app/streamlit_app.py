"""AI Business Insights Engine - Streamlit app.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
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

# Validated reference palette (light). Status text uses darker steps for contrast.
BLUE, BLUE_BAND, GRAY, GRID = "#257de0", "rgba(37,125,224,0.14)", "#9a9a9a", "#ececec"
BAD, GOOD, INK, INK2 = "#dc3c3d", "#0aac23", "#191919", "#666666"
DATASETS = {"Olist marketplace (Brazil)": "config/olist.yaml",
            "Online gift retailer (UK)": "config/uci_retail.yaml"}
DEMO_DIR = ROOT / "data" / "demo_runs"
FEATURED = {  # real incidents the analyst found - good starting points for a walkthrough
    "config/olist.yaml": {"2017-08-28": "New seller boom",
                          "2017-11-20": "Black Friday",
                          "2018-02-26": "Late deliveries",
                          "2018-05-21": "Revenue drop"},
    "config/uci_retail.yaml": {"2011-01-17": "Big cancellation"},
}
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="AI Business Insights Engine", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }
section[data-testid="stSidebar"] { width: 312px !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }

.topbar { display: flex; justify-content: space-between; align-items: flex-end;
          border-bottom: 1px solid #ececec; padding-bottom: 14px; margin-bottom: 6px; }
.brand { font-size: 19px; font-weight: 650; color: #191919; letter-spacing: -0.01em; }
.brand-sub { font-size: 13px; color: #666; margin-top: 2px; }
.context { font-size: 13px; color: #666; text-align: right; line-height: 1.5; }
.context b { color: #191919; font-weight: 600; }

button[data-baseweb="tab"] p { font-size: 14px; font-weight: 500; }
.stTabs [data-baseweb="tab-list"] { gap: 18px; }

.kpi { border: 1px solid #ececec; border-radius: 10px; padding: 13px 15px 12px; background: #fff;
       min-height: 122px; }
.kpi.alert { border-color: #f1c0c0; background: #fffafa; }
.kpi-label { font-size: 12.5px; color: #666; font-weight: 500; line-height: 1.3; min-height: 2.6em; }
.kpi-value { font-size: 23px; font-weight: 600; color: #191919; margin: 3px 0 1px; white-space: nowrap;
             font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.kpi-delta { font-size: 12.5px; color: #666; font-variant-numeric: tabular-nums; }
.kpi-delta.bad { color: #b42318; } .kpi-delta.good { color: #067a1a; }
.chip { display: inline-block; font-size: 10.5px; font-weight: 600; padding: 1px 7px; border-radius: 999px;
        margin-left: 6px; vertical-align: 1px; letter-spacing: 0.02em; }
.chip.alert { background: #fdecec; color: #b42318; } .chip.up { background: #e9f6ec; color: #067a1a; }

.section-title { font-size: 15px; font-weight: 600; color: #191919; margin: 4px 0 2px; }
.section-note { font-size: 13px; color: #666; margin-bottom: 8px; }
.row { display: flex; justify-content: space-between; align-items: center; gap: 12px;
       padding: 10px 0; border-bottom: 1px solid #f1f1f1; font-size: 14px; }
.row-main { color: #191919; font-weight: 500; }
.row-sub { color: #666; font-size: 12.5px; margin-top: 1px; }
.row-val { font-variant-numeric: tabular-nums; white-space: nowrap; color: #b42318; font-weight: 500; }
.row-val span { color: #666; font-weight: 400; }
.empty { color: #666; font-size: 14px; padding: 10px 0; }

.st-key-memo { border: 1px solid #ececec; border-radius: 12px; padding: 22px 28px 14px; background: #fff; }
.st-key-memo p, .st-key-memo li { font-size: 14.5px; line-height: 1.65; color: #222; }
.st-key-memo h3 { font-size: 15px; font-weight: 600; margin: 18px 0 4px; color: #191919; }
.st-key-memo strong { font-weight: 600; }
.memo-meta { font-size: 12px; color: #888; border-top: 1px solid #f1f1f1; padding-top: 10px; margin-top: 12px; }

.step { display: flex; gap: 12px; padding: 9px 0; border-bottom: 1px solid #f4f4f4; }
.step-n { flex: 0 0 22px; height: 22px; border-radius: 50%; background: #f1f3f6; color: #555;
          font-size: 11.5px; font-weight: 600; display: flex; align-items: center; justify-content: center; }
.step-name { font-size: 13.5px; font-weight: 600; color: #191919; }
.step-detail { font-size: 12.5px; color: #666; line-height: 1.45; margin-top: 1px; }
.tag { font-size: 10.5px; font-weight: 500; border: 1px solid #e3e3e3; border-radius: 4px; padding: 0 5px;
       color: #666; margin-left: 6px; }
.tag.llm { border-color: #c9d9f6; color: #1b64be; background: #f4f8fe; }
.verified { font-size: 12.5px; color: #067a1a; margin-top: 10px; }
.unverified { font-size: 12.5px; color: #b42318; margin-top: 10px; }

.status { font-size: 12.5px; color: #666; line-height: 1.5; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; vertical-align: 1px; }
.stat-big { font-size: 30px; font-weight: 600; color: #191919; font-variant-numeric: tabular-nums; }
.stat-label { font-size: 13px; color: #666; }
.stat-sub { font-size: 12px; color: #888; margin-top: 2px; }
.prose p, .prose li { font-size: 14.5px; line-height: 1.65; color: #222; max-width: 820px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & caching
@st.cache_resource(show_spinner="Loading data...")
def load_dataset(cfg: str) -> Dataset:
    return Dataset(cfg)


@st.cache_data(show_spinner=False)
def kpi_scan(cfg: str) -> pd.DataFrame:
    return detect.scan(load_dataset(cfg))


@st.cache_data(show_spinner="Checking every segment...")
def hidden_scan(cfg: str, week: str) -> pd.DataFrame:
    d = detect.deep_scan(load_dataset(cfg), week=week)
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


def nice_date(d) -> str:
    return pd.Timestamp(d).strftime("%-d %b %Y") if sys.platform != "win32" else pd.Timestamp(d).strftime("%#d %b %Y")


def compact(ds: Dataset, metric: str, v: float) -> str:
    """Short KPI-card value: R$407k instead of R$407,169 (the exact value is in the tooltip)."""
    if ds.metrics[metric].format == "money" and abs(v) >= 100_000:
        sign = "-" if v < 0 else ""
        v = abs(v)
        return f"{sign}{ds.currency}{v / 1e6:.2f}M" if v >= 1e6 else f"{sign}{ds.currency}{v / 1e3:,.0f}k"
    return ds.fmt(metric, v)


def esc(x) -> str:
    return html.escape(str(x))


def chart_layout(fig: go.Figure, height: int = 330, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=4, r=8, t=36 if title else 8, b=8),
                      title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK2, size=12),
                      hovermode="x unified", plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.1, yanchor="top", x=0, xanchor="left",
                                  font=dict(color=INK2, size=12)))
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, showgrid=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False)
    return fig


def tick_format(ds: Dataset, metric: str) -> dict:
    f = ds.metrics[metric].format
    return {"pct": dict(tickformat=".0%"), "money": dict(tickprefix=ds.currency, tickformat=",.0f"),
            "int": dict(tickformat=",.0f")}.get(f, dict(tickformat=",.1f"))


# ------------------------------------------------------------------ sidebar
llm = LLM()
with st.sidebar:
    ds_name = st.selectbox("Dataset", list(DATASETS))
    cfg = DATASETS[ds_name]
    ds = load_dataset(cfg)
    scan = kpi_scan(cfg)
    bad_weeks = set(scan.loc[scan["flag"] & scan["is_bad"], "week"])
    weeks = list(reversed(ds.weeks[ds.min_history:]))
    featured = FEATURED.get(cfg, {})
    inc_key, week_key = f"incident_{cfg}", f"week_{cfg}"

    def jump_to_incident():               # picking an incident moves the week selector
        k = st.session_state.get(inc_key)
        if k in featured:
            st.session_state[week_key] = pd.Timestamp(k)

    def clear_incident():                 # picking another week by hand clears the incident
        if st.session_state.get(week_key) != pd.Timestamp(st.session_state.get(inc_key) or "1900-01-01"):
            st.session_state[inc_key] = "None"

    st.selectbox("Jump to a known incident", ["None"] + list(featured), key=inc_key, on_change=jump_to_incident,
                 format_func=lambda k: "Choose..." if k == "None" else f"{nice_date(k)} · {featured[k]}")
    week_ts = st.selectbox("Week", weeks, key=week_key, on_change=clear_incident,
                           format_func=lambda w: f"{nice_date(w)}" + ("  ·  alert" if w in bad_weeks else ""))
    week = str(pd.Timestamp(week_ts).date())
    st.caption("Weeks start on Monday. \"alert\" marks weeks where a KPI moved beyond its normal range.")
    st.divider()
    if llm.available:
        status = (f"<span class='dot' style='background:{GOOD}'></span>Live AI on "
                  f"({esc(llm.provider)})")
    else:
        status = (f"<span class='dot' style='background:{GRAY}'></span>Offline mode: statistics run live, "
                  "memos come from saved AI runs or a template.")
    st.markdown(f"<div class='status'>{status}<br><br>{esc(ds.name)} · {len(ds.frame):,} rows · "
                f"{len(ds.weeks)} weeks<br>{nice_date(ds.weeks[0])} to {nice_date(ds.weeks[-1])}</div>",
                unsafe_allow_html=True)

st.markdown(f"""
<div class="topbar">
  <div><div class="brand">AI Business Insights Engine</div>
       <div class="brand-sub">What changed this week, why, and what to do next</div></div>
  <div class="context"><b>{esc(ds.name)}</b><br>Week of {nice_date(week)}</div>
</div>""", unsafe_allow_html=True)

tab_mon, tab_inv, tab_ask, tab_proof, tab_how = st.tabs(
    ["Overview", "Investigation", "Ask", "Evaluation", "Method"])

# ------------------------------------------------------------------ Overview
with tab_mon:
    wk = scan[scan["week"] == pd.Timestamp(week)].set_index("metric")
    cards = []
    for key in ds.watch:
        m, r = ds.metrics[key], wk.loc[key]
        delta_txt, cls = "no baseline yet", ""
        if pd.notna(r["expected"]):
            d = r["actual"] - r["expected"]
            arrow = "▲" if d > 0 else "▼"
            delta_txt = (f"{arrow} {abs(d) * 100:.1f} pts vs normal" if m.format == "pct"
                         else f"{arrow} {abs(r['rel_change']) * 100:.0f}% vs normal")
            better = (d > 0) == m.higher_is_better
            cls = "good" if (better and abs(r["z"]) >= 1) else ("bad" if abs(r["z"]) >= 1 else "")
        chip = ("<span class='chip alert'>ALERT</span>" if r["flag"] and r["is_bad"]
                else ("<span class='chip up'>UNUSUAL</span>" if r["flag"] else ""))
        cards.append(f"""<div class="kpi {'alert' if r['flag'] and r['is_bad'] else ''}">
            <div class="kpi-label">{esc(m.label)}{chip}</div>
            <div class="kpi-value" title="{esc(ds.fmt(key, r['actual']))}">{esc(compact(ds, key, r['actual']))}</div>
            <div class="kpi-delta {cls}">{delta_txt}</div></div>""")
    for col, card in zip(st.columns(len(cards)), cards):
        col.markdown(card, unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([5, 3], gap="large")
    with left:
        metric = st.selectbox("Metric", ds.watch, format_func=lambda k: ds.metrics[k].label,
                              label_visibility="collapsed")
        s = scan[scan["metric"] == metric]
        fig = go.Figure()
        fig.add_scatter(x=s["week"], y=s["expected"], name="Normal (8-week baseline)", mode="lines",
                        line=dict(color=GRAY, width=1.5, dash="dot"))
        fig.add_scatter(x=s["week"], y=s["actual"], name="Actual", mode="lines", line=dict(color=BLUE, width=2))
        for bad, color, name in [(True, BAD, "Alert"), (False, GOOD, "Unusual, but good")]:
            a = s[s["flag"] & (s["is_bad"] == bad)]
            fig.add_scatter(x=a["week"], y=a["actual"], name=name, mode="markers",
                            marker=dict(color=color, size=9, line=dict(color="white", width=2)))
        fig.add_vline(x=pd.Timestamp(week), line=dict(color="#bbbbbb", width=1, dash="dash"))
        fig.update_yaxes(**tick_format(ds, metric))
        st.plotly_chart(chart_layout(fig, title=f"{ds.metrics[metric].label}, weekly"),
                        width="stretch", config=CHART_CONFIG)
    with right:
        st.markdown("<div class='section-title'>Segments that got worse</div>"
                    "<div class='section-note'>Every segment compared with its own history. Rows marked "
                    "<b>hidden</b> sit behind a total that looks normal.</div>", unsafe_allow_html=True)
        hid = hidden_scan(cfg, week)
        if len(hid):
            rows = []
            flagged_totals = set(wk.index[wk["flag"]])
            for r in hid.head(8).itertuples():
                tag = "" if r.metric in flagged_totals else "<span class='chip alert'>HIDDEN</span>"
                rows.append(f"""<div class="row"><div><div class="row-main">{esc(ds.metrics[r.metric].label)}{tag}</div>
                    <div class="row-sub">{esc(ds.dimensions[r.dimension].label)}: {esc(r.segment)}</div></div>
                    <div class="row-val"><span>{esc(ds.fmt(r.metric, r.expected))} →</span>
                    {esc(ds.fmt(r.metric, r.actual))}</div></div>""")
            st.markdown("".join(rows), unsafe_allow_html=True)
        else:
            st.markdown("<div class='empty'>Nothing unusual in any segment this week.</div>",
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ Investigation
with tab_inv:
    saved = demo_run(cfg, week)
    h1, h2 = st.columns([3, 2])
    h1.markdown(f"<div class='section-title' style='font-size:17px'>Investigation for the week of "
                f"{nice_date(week)}</div><div class='section-note'>Seven agents check the KPIs, look for the cause, "
                "forecast the next weeks and write a short memo.</div>", unsafe_allow_html=True)
    with h2:
        b1, b2 = st.columns(2)
        go_btn = b1.button("Run analysis", type="primary", width="stretch")
        live_btn = b2.button("Re-run with live AI", disabled=not (saved and llm.available), width="stretch",
                             help="Known incidents open a saved AI run instantly. This runs every agent again live.")
    if live_btn:
        st.session_state["ran_for"] = (cfg, week, "live")
    elif go_btn:
        st.session_state["ran_for"] = (cfg, week, "saved" if saved else ("live" if llm.available else "offline"))
    ran = st.session_state.get("ran_for")
    if ran and ran[:2] == (cfg, week):
        mode = ran[2]
        if mode == "live":
            with st.spinner("Running all agents with live AI. On the free tier this takes 30 to 90 seconds."):
                state = run_analyst(cfg, week, True)
        else:
            with st.spinner("Running the analysis..."):
                state = run_analyst(cfg, week, False)
            if mode == "saved" and state.get("focus"):
                state["memo"] = saved["memo"]
                state["memo_source"] = f"Saved live AI run · {saved.get('model')} · {saved.get('generated_on')}"
                state["trace"] = saved.get("trace", state["trace"])
                state["verifier"] = saved.get("verifier", state.get("verifier"))
        src = state.get("memo_source", "")
        src = {"llm": f"Written live by {llm.provider}", "offline": "Template memo (no AI)"}.get(src, src)

        c1, c2 = st.columns([2, 1], gap="large")
        with c1:
            with st.container(key="memo"):
                st.markdown(state["memo"])
                st.markdown(f"<div class='memo-meta'>{esc(src)}</div>", unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='section-title'>How this memo was produced</div>", unsafe_allow_html=True)
            steps = []
            for i, t in enumerate(state["trace"], 1):
                tag = "<span class='tag llm'>LLM</span>" if t["llm"] else "<span class='tag'>stats</span>"
                steps.append(f"""<div class="step"><div class="step-n">{i}</div><div>
                    <div class="step-name">{esc(t['agent'])}{tag}</div>
                    <div class="step-detail">{esc(t['detail'])}</div></div></div>""")
            v = state.get("verifier", {})
            check = ("<div class='verified'>✓ Every number in the memo was matched to the computed data.</div>"
                     if v and v.get("passed") else
                     (f"<div class='unverified'>Unmatched numbers: {esc(v.get('unsupported'))}</div>" if v else ""))
            st.markdown("".join(steps) + check, unsafe_allow_html=True)

        for inv in state.get("investigations", []) or []:
            key = inv["metric"]
            with st.expander(f"Evidence · {inv['metric_label']}", expanded=False):
                e1, e2 = st.columns(2, gap="large")
                rc = inv.get("root_cause")
                with e1:
                    if rc:
                        segs = rc["segments"]
                        names = [s["segment"][:30] for s in segs]
                        fig = go.Figure()
                        fig.add_bar(y=names, x=[s["movement_share"] for s in segs], name="Share of the change",
                                    orientation="h", marker=dict(color=BLUE, cornerradius=4))
                        fig.add_bar(y=names, x=[s["size_share"] for s in segs], name="Usual share of the business",
                                    orientation="h", marker=dict(color="#c8c8c8", cornerradius=4))
                        fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=True)
                        fig.update_yaxes(autorange="reversed")
                        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.12, hovermode="y unified")
                        st.plotly_chart(chart_layout(fig, 250, f"Where it happened: {rc['label']}"),
                                        width="stretch", config=CHART_CONFIG)
                        st.caption("A segment is a likely cause when it accounts for much more of the change "
                                   "than its usual share of the business.")
                    else:
                        st.markdown("<div class='section-title'>No single cause</div><div class='section-note'>"
                                    "No segment accounts for more of the change than its usual share. The whole "
                                    "business moved, which points to a platform-wide or external cause.</div>",
                                    unsafe_allow_html=True)
                    ids = [d for d in inv.get("drivers", []) if d["type"] == "identity"]
                    if ids:
                        st.markdown("<div class='section-note'>" + " · ".join(
                            f"{esc(ds.metrics[d['driver']].label)} {d['change'] * 100:+.0f}%" for d in ids)
                            + "</div>", unsafe_allow_html=True)
                with e2:
                    fc = inv.get("forecast")
                    if fc:
                        h = pd.DataFrame(fc["history"]).tail(20)
                        f = pd.DataFrame(fc["forecast"])
                        fig = go.Figure()
                        fig.add_scatter(x=list(f["week"]) + list(f["week"])[::-1],
                                        y=list(f["high"]) + list(f["low"])[::-1], fill="toself", mode="lines",
                                        fillcolor=BLUE_BAND, line=dict(width=0), name="Likely range (80%)",
                                        hoverinfo="skip")
                        fig.add_scatter(x=h["week"], y=h["value"], name="Actual", mode="lines",
                                        line=dict(color=BLUE, width=2))
                        # start the dashed forecast at the last actual week so the two lines join
                        fig.add_scatter(x=[h["week"].iloc[-1]] + list(f["week"]),
                                        y=[h["value"].iloc[-1]] + list(f["value"]), name="Forecast", mode="lines",
                                        line=dict(color=BLUE, width=2, dash="dash"))
                        fig.update_yaxes(**tick_format(ds, key))
                        st.plotly_chart(chart_layout(fig, 250, "Next four weeks if nothing changes"),
                                        width="stretch", config=CHART_CONFIG)
    else:
        st.markdown("<div class='empty'>Choose a week in the sidebar and press <b>Run analysis</b>. "
                    "Weeks under \"Jump to a known incident\" are good places to start.</div>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ Ask
with tab_ask:
    st.markdown("<div class='section-title' style='font-size:17px'>Ask a question about the data</div>"
                "<div class='section-note'>The assistant answers by calling tools: trends, breakdowns, the "
                "root-cause engine, or a read-only SQL query. You can open every answer to see the calls behind "
                "it.</div>", unsafe_allow_html=True)
    if not llm.available:
        st.markdown("<div class='empty'>Questions need an AI key, which is not set on this deployment. "
                    "The other tabs work without one.</div>", unsafe_allow_html=True)
    hist_key = f"chat_{cfg}"
    st.session_state.setdefault(hist_key, [])
    examples = {"config/olist.yaml": ["Why did revenue drop in the week of 2018-05-21?",
                                      "Which 5 product categories had the highest late delivery rate in 2018?",
                                      "How did the bad review rate in RJ change over the last 8 weeks?"],
                "config/uci_retail.yaml": ["Which countries outside the UK bring the most revenue?",
                                           "How did revenue from new customers change in 2011?",
                                           "What happened to cancellations in the week of 2011-01-17?"]}[cfg]
    pill_key = f"examples_{cfg}"

    def use_example():                    # a pill asks once, then clears itself
        st.session_state["pending_q"] = st.session_state.get(pill_key)
        st.session_state[pill_key] = None

    st.pills("Try one of these", examples, key=pill_key, on_change=use_example, disabled=not llm.available)
    clicked = st.session_state.pop("pending_q", None)
    avatars = {"user": ":material/person:", "assistant": ":material/query_stats:"}
    chat_box = st.container()             # conversation renders above the input box
    for turn in st.session_state[hist_key]:
        with chat_box.chat_message(turn["role"], avatar=avatars[turn["role"]]):
            st.markdown(turn["content"])
            if turn.get("steps"):
                with st.expander(f"Tool calls ({len(turn['steps'])})"):
                    st.json(turn["steps"])
    question = st.chat_input("Ask about revenue, orders, deliveries, reviews...", disabled=not llm.available) \
        or clicked
    if question:
        with chat_box.chat_message("user", avatar=avatars["user"]):
            st.markdown(question)
        with chat_box.chat_message("assistant", avatar=avatars["assistant"]), st.spinner("Looking into it..."):
            past = [{"role": t["role"], "content": t["content"]} for t in st.session_state[hist_key][-6:]]
            try:
                res = QA(ds, llm).ask(question, past)
            except Exception as e:
                res = {"answer": f"The AI service did not respond ({str(e)[:80]}). Please try again in a minute.",
                       "steps": []}
            st.markdown(res["answer"])
            if res["steps"]:
                with st.expander(f"Tool calls ({len(res['steps'])})"):
                    st.json(res["steps"])
        st.session_state[hist_key] += [{"role": "user", "content": question},
                                       {"role": "assistant", "content": res["answer"], "steps": res["steps"]}]

# ------------------------------------------------------------------ Evaluation
with tab_proof:
    st.markdown("<div class='section-title' style='font-size:17px'>How often does it find the right cause?</div>"
                "<div class='prose'><p>Known problems were planted into the real data, for example removing most "
                "of one payment type's orders in a random week or making one state's deliveries late, and the "
                "analyst was scored on whether it named that exact cause. Thresholds were tuned on a separate "
                "development set; the figures below come from a test set that was never used for tuning.</p></div>",
                unsafe_allow_html=True)
    res_file = ROOT / "eval" / "results_test.json"
    if res_file.exists():
        r = json.loads(res_file.read_text(encoding="utf-8"))
        sm = r["summary"]
        stats = [(f"{sm['root_cause_top1']:.0%}", "Correct root cause", f"{sm['n']} test scenarios"),
                 (f"{sm['detection_rate']:.0%}", "Problems detected", f"{sm['detection_total_only']:.0%} from totals alone"),
                 (f"{sm['by_kind']['broad_drop']['top1']:.0%}", "Business-wide drops recognised",
                  "says 'no single cause' instead of guessing"),
                 (f"{sm['alerts_per_normal_week']['deep_scan_bad_only']:.1f}", "Alerts in a normal week",
                  "segment-level, on unmodified data")]
        for col, (v, label, sub) in zip(st.columns(4), stats):
            col.markdown(f"<div class='kpi'><div class='stat-big'>{v}</div><div class='stat-label'>{label}</div>"
                         f"<div class='stat-sub'>{sub}</div></div>", unsafe_allow_html=True)
        st.write("")
        kinds = {"segment_drop": "One segment loses most of its orders",
                 "segment_late": "One segment's deliveries turn late",
                 "broad_drop": "The whole business drops"}
        st.dataframe(pd.DataFrame([{"Scenario": kinds.get(k, k), "Cases": v["n"], "Detected": f"{v['detected']:.0%}",
                                    "Correct cause": f"{v['top1']:.0%}"} for k, v in sm["by_kind"].items()]),
                     hide_index=True, width="stretch")
        with st.expander("Every test scenario"):
            sc = pd.DataFrame(r["scenarios"])
            st.dataframe(sc[["id", "kind", "week", "dimension", "segment", "found_dimension", "found_segments",
                             "detected", "top1"]], hide_index=True, width="stretch")
    else:
        st.markdown("<div class='empty'>Run <code>python -m eval.plant --split test</code> to produce the "
                    "evaluation.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ Method
with tab_how:
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent"; pad=0.2; nodesep=0.35;
      node [shape=box, style="rounded,filled", fontname="Inter,Helvetica", fontsize=11, color="#d9d9d9",
            fontcolor="#191919", penwidth=1];
      edge [color="#9a9a9a", arrowsize=0.6, fontname="Inter,Helvetica", fontsize=9, fontcolor="#666666"];
      data [label="Business data\\n+ YAML semantic layer", fillcolor="#f4f4f4"];
      mon [label="Monitor\\nrobust z-score, segment scan", fillcolor="#e8f1fc"];
      tri [label="Triage\\nLLM", fillcolor="#fdf0e8"];
      inv [label="Investigator\\nmix/rate, concentration", fillcolor="#e8f1fc"];
      fc  [label="Forecaster\\nexp. smoothing", fillcolor="#e8f1fc"];
      adv [label="Advisor\\nLLM", fillcolor="#fdf0e8"];
      wr  [label="Writer\\nLLM", fillcolor="#fdf0e8"];
      ver [label="Verifier\\nnumbers must match", fillcolor="#eaf6ec"];
      data -> mon -> tri -> inv -> fc -> adv -> wr -> ver; ver -> wr [label="retry", style=dashed];
      tri -> wr [label="nothing unusual", style=dashed]; }""")
    st.caption("Blue: statistics in Python and DuckDB · Orange: language model · Green: check on the output")
    st.markdown("""<div class="prose">

**The language model never calculates.** All statistics are computed in Python and DuckDB. The model decides what to look at and writes the memo from a fact sheet, and a verifier rejects any memo that contains a number not found in that fact sheet.

**Any business, one config file.** Metrics are declared as `SUM(numerator) / SUM(denominator)` together with the dimensions and their hierarchy. The same code runs on a Brazilian marketplace and a UK gift retailer; switch between them in the sidebar.

**It can say "no single cause".** When the whole business moves together, the analyst reports that instead of picking a weak culprit.

**Safe queries.** SQL written by the model runs on a separate DuckDB connection with file access disabled and settings locked.

**No key, no problem.** Every AI step has a deterministic fallback, so the app keeps working when a free API limit is reached.

</div>""", unsafe_allow_html=True)
