"""The multi-agent analyst, orchestrated with LangGraph.

    Monitor -> Triage -> Investigator -> Forecaster -> Advisor -> Writer -> Verifier
                 |                                                  ^         |
                 +-- nothing unusual -------------------------------+         |
                                                     Writer <-- retry once ---+

Deterministic agents (Monitor, Investigator, Forecaster) do all the maths.
LLM agents (Triage, Advisor, Writer) reason and write, using ONLY the fact sheet.
The Verifier rejects any memo containing a number that is not in the fact sheet.
Every LLM agent has an offline fallback, so the system still works with no API key.
"""
from __future__ import annotations

import json
import time
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from .. import detect, forecast, rootcause
from ..llm import LLM
from ..semantic import Dataset
from . import brief

MAX_FOCUS = 3


class State(TypedDict, total=False):
    week: str
    alerts: list[dict]            # total-level KPI anomalies
    hidden: list[dict]            # deep-scan segment anomalies
    focus: list[dict]             # what Triage chose to investigate (+ why)
    investigations: list[dict]
    facts: list[dict]
    actions: list[dict]
    memo: str
    memo_source: str              # "llm" | "offline"
    verifier: dict
    retries: int
    trace: list[dict]


class Analyst:
    def __init__(self, ds: Dataset, llm: LLM | None = None):
        self.ds = ds
        self.llm = llm or LLM()
        g = StateGraph(State)
        for name in ["monitor", "triage", "investigate", "forecast", "advise", "write", "verify"]:
            g.add_node(name, getattr(self, name))
        g.set_entry_point("monitor")
        g.add_edge("monitor", "triage")
        g.add_conditional_edges("triage", lambda s: "investigate" if s["focus"] else "write")
        g.add_edge("investigate", "forecast")
        g.add_edge("forecast", "advise")
        g.add_edge("advise", "write")
        g.add_edge("write", "verify")
        g.add_conditional_edges("verify", lambda s: "write" if (not s["verifier"]["passed"]
                                                                and s.get("memo_source") == "llm"
                                                                and s.get("retries", 0) < 2) else END)
        self.graph = g.compile()

    def run(self, week=None) -> State:
        week = str(pd.Timestamp(week or self.ds.weeks[-1]).date())
        return self.graph.invoke({"week": week, "trace": [], "retries": 0})

    # ------------------------------------------------------------------ helpers
    def _log(self, state: State, agent: str, detail: str, t0: float, used_llm: bool = False) -> list:
        return state.get("trace", []) + [{"agent": agent, "detail": detail, "llm": used_llm,
                                          "seconds": round(time.time() - t0, 2)}]

    # ------------------------------------------------------------------- agents
    def monitor(self, state: State) -> dict:
        t0 = time.time()
        al = detect.alerts(self.ds, state["week"])
        hidden = detect.deep_scan(self.ds, week=state["week"])
        if len(hidden):
            flagged = set(al["metric"]) if len(al) else set()
            hidden = hidden[hidden["is_bad"] & ~hidden["metric"].isin(flagged)].head(8)
        alerts = [{"metric": r.metric, "label": self.ds.metrics[r.metric].label,
                   "actual": self.ds.fmt(r.metric, r.actual), "expected": self.ds.fmt(r.metric, r.expected),
                   "z": round(float(r.z), 1), "is_bad": bool(r.is_bad)} for r in al.itertuples()]
        hid = [{"metric": r.metric, "label": self.ds.metrics[r.metric].label,
                "dimension": self.ds.dimensions[r.dimension].label, "dimension_key": r.dimension,
                "segment": r.segment, "actual": self.ds.fmt(r.metric, r.actual),
                "expected": self.ds.fmt(r.metric, r.expected), "z": round(float(r.z), 1)}
               for r in (hidden.itertuples() if len(hidden) else [])]
        detail = f"{len(alerts)} KPI alert(s), {len(hid)} segment problem(s) hidden behind normal totals"
        return {"alerts": alerts, "hidden": hid, "trace": self._log(state, "Monitor", detail, t0)}

    def triage(self, state: State) -> dict:
        t0 = time.time()
        cands = [{"metric": a["metric"], "kind": "kpi", **a} for a in state["alerts"]]
        seen = {c["metric"] for c in cands}
        for h in state["hidden"]:
            if h["metric"] not in seen:
                cands.append({"kind": "hidden", **h})
                seen.add(h["metric"])
        if not cands:
            return {"focus": [], "trace": self._log(state, "Triage", "Nothing unusual - no investigation needed", t0)}
        bad = [c for c in cands if c.get("is_bad", True)]
        good = [c for c in cands if not c.get("is_bad", True) and (abs(c["z"]) >= 5 or not bad)]
        default = (sorted(bad, key=lambda c: -abs(c["z"])) + sorted(good, key=lambda c: -abs(c["z"])))[:MAX_FOCUS]
        if not default:
            return {"focus": [], "trace": self._log(state, "Triage", "Only small positive moves - nothing to investigate", t0)}
        focus, used = [dict(c, why="Largest bad move vs normal") for c in default], False
        if self.llm.available:
            try:
                out = self.llm.json(
                    "You are the triage agent of a business analytics team. Pick at most "
                    f"{MAX_FOCUS} issues worth a manager's attention this week. Prefer moves that hurt "
                    "customers or revenue; skip good news unless it is very large. Avoid picking two issues "
                    "that are obviously the same story. Answer JSON: "
                    '{"picks": [{"metric": "<metric key>", "why": "<one sentence>"}]}',
                    f"Business: {self.ds.description}\nCandidates:\n{json.dumps(cands, indent=1)}")
                by = {c["metric"]: c for c in cands}
                picks = [dict(by[p["metric"]], why=p.get("why", "")) for p in out.get("picks", [])
                         if p.get("metric") in by][:MAX_FOCUS]
                if picks:
                    focus, used = picks, True
            except Exception as e:                          # offline fallback keeps the run alive
                focus[0]["why"] += f" (LLM unavailable: {str(e)[:60]})"
        detail = "Investigating: " + ", ".join(self.ds.metrics[f["metric"]].label for f in focus)
        return {"focus": focus, "trace": self._log(state, "Triage", detail, t0, used)}

    def investigate(self, state: State) -> dict:
        t0 = time.time()
        invs = [rootcause.investigate(self.ds, f["metric"], state["week"]) for f in state["focus"]]
        parts = []
        for inv in invs:
            rc = inv["root_cause"]
            parts.append(f"{inv['metric_label']}: " + (
                f"{rc['label']} = {', '.join(s['segment'] for s in rc['segments'])}" if rc else "broad-based"))
        return {"investigations": invs, "trace": self._log(state, "Investigator", "; ".join(parts), t0)}

    def forecast(self, state: State) -> dict:
        t0 = time.time()
        facts = []
        for inv in state["investigations"]:
            try:
                fc = forecast.forecast(self.ds, inv["metric"], upto_week=state["week"])
            except Exception:                    # a forecast failure must not sink the whole report
                fc = None
            inv["forecast"] = fc
            facts.append(brief.investigation_facts(self.ds, inv, fc))
        return {"investigations": state["investigations"], "facts": facts,
                "trace": self._log(state, "Forecaster", f"4-week outlook for {len(facts)} metric(s)", t0)}

    def advise(self, state: State) -> dict:
        t0 = time.time()
        actions, used = offline_actions(state["facts"]), False
        if self.llm.available:
            try:
                out = self.llm.json(
                    "You are a senior business analyst. Propose 2-4 concrete, prioritized actions a manager "
                    "can take this week. Each action must follow from a finding in the facts. The facts show "
                    "WHERE a change is concentrated, not WHY: the first action for a problem should confirm the "
                    "cause with the owning team; keep actions proportionate (no drastic steps before the cause "
                    "is confirmed). Do not invent numbers: you may only use numbers exactly as written in the "
                    "facts. Answer JSON: "
                    '{"actions": [{"action": "...", "owner": "<team>", "because": "<finding it addresses>", '
                    '"priority": "high|medium|low"}]}',
                    f"Business: {self.ds.description}\nFacts:\n{json.dumps(state['facts'], indent=1, ensure_ascii=False)}")
                if out.get("actions"):
                    actions, used = out["actions"][:4], True
            except Exception:
                pass
        return {"actions": actions, "trace": self._log(state, "Advisor", f"{len(actions)} action(s)", t0, used)}

    def write(self, state: State) -> dict:
        t0 = time.time()
        facts, actions = state.get("facts", []), state.get("actions", [])
        if not state.get("focus"):
            memo = (f"## Weekly business check - week of {state['week']}\n\n"
                    "**All monitored KPIs are within their normal range.** No investigation needed this week.")
            return {"memo": memo, "memo_source": "offline",
                    "trace": self._log(state, "Writer", "All-clear memo", t0)}
        memo, source = offline_memo(state["week"], facts, actions), "offline"
        if self.llm.available:
            feedback = ""
            if state.get("verifier") and not state["verifier"]["passed"]:
                feedback = ("\nYour previous draft used numbers that are NOT in the facts: "
                            f"{state['verifier']['unsupported']}. Remove or replace them with numbers from the facts.")
            try:
                msg = self.llm.chat([
                    {"role": "system", "content":
                     "You write a one-page executive memo for a busy manager. Markdown. Sections: "
                     "a bold one-line headline; '### What happened'; '### Why'; '### What happens next'; "
                     "'### Recommended actions'; '### Confidence & caveats'. Plain business English, short "
                     "sentences, no jargon (say 'share of the drop', not 'movement share'). Describe direction "
                     "in words and drop the sign: 'revenue fell 42%', never 'a decrease of -42%'. "
                     "Say 'improved' or 'worsened' only according to the facts' 'direction' field. "
                     "STRICT RULE: use only numbers that appear in the facts, copied exactly. Never compute "
                     "new numbers. The facts show WHERE a change is concentrated, not WHY it happened: never "
                     "state a reason the facts do not contain (e.g. 'a product defect') - phrase possible "
                     "explanations as hypotheses to check. If the verdict is BROAD-BASED, say clearly that no "
                     "single segment explains it and list what to check (platform-wide or external causes)."},
                    {"role": "user", "content":
                     f"Business: {self.ds.description}\nWeek of {state['week']}\n"
                     f"Facts:\n{json.dumps(facts, indent=1, ensure_ascii=False)}\nActions:\n{json.dumps(actions, indent=1, ensure_ascii=False)}{feedback}"}],
                    temperature=0.3)
                if msg.content:
                    memo, source = msg.content.strip(), "llm"
            except Exception:
                pass
        return {"memo": memo, "memo_source": source, "retries": state.get("retries", 0) + (1 if state.get("verifier") else 0),
                "trace": self._log(state, "Writer", f"Memo drafted ({source})", t0, source == "llm")}

    def verify(self, state: State) -> dict:
        t0 = time.time()
        allowed = brief.allowed_numbers(state.get("facts", []), state.get("actions", []), state["week"])
        bad = brief.unsupported_numbers(state["memo"], allowed)
        passed = not bad
        out: dict[str, Any] = {"verifier": {"passed": passed, "unsupported": bad}}
        if not passed and (state.get("retries", 0) >= 2 or state.get("memo_source") != "llm"):
            # Still failing after retries: fall back to the template memo, which is correct by construction.
            out["memo"] = offline_memo(state["week"], state["facts"], state["actions"])
            out["memo_source"] = "offline (LLM memo rejected by verifier)"
            out["verifier"]["passed"] = True
        detail = "All numbers traced to the facts" if passed else f"Rejected numbers not in facts: {bad[:5]}"
        out["trace"] = self._log(state, "Verifier", detail, t0)
        return out


# --------------------------------------------------------------- offline fallbacks
def offline_actions(facts: list[dict]) -> list[dict]:
    acts = []
    for f in facts:
        rc = f.get("root_cause")
        where = (f"{rc['dimension']} = {', '.join(s['segment'] for s in rc['segments'])}" if rc else None)
        if not rc:
            acts.append({"action": f"Check platform-wide causes behind the {f['metric']} move: site or app "
                                   "outage, checkout/payment errors, tracking changes, holidays or external events.",
                         "owner": "Operations + Engineering", "because": f"{f['metric']} moved across all segments",
                         "priority": "high" if f["direction"] == "worse" else "medium"})
        elif f["direction"] == "worse":
            acts.append({"action": f"Escalate {f['metric']} problem in {where} with the owning team and get "
                                   "a root-cause report within 48 hours.",
                         "owner": "Segment owner", "because": f"{where} makes {rc['together_they_make']}",
                         "priority": "high"})
        else:
            acts.append({"action": f"Find out what is working in {where} and whether it can be repeated.",
                         "owner": "Growth", "because": f"{where} drives the improvement in {f['metric']}",
                         "priority": "medium"})
    return acts[:4]


def offline_memo(week: str, facts: list[dict], actions: list[dict]) -> str:
    lines = [f"**{facts[0]['metric']} {facts[0]['direction']}: {facts[0]['before']} -> {facts[0]['now']} "
             f"({facts[0]['change']}) in the week of {week}.**", "", "### What happened"]
    for f in facts:
        lines.append(f"- **{f['metric']}**: {f['before']} -> {f['now']} ({f['change']}) vs {f['baseline']}.")
    lines += ["", "### Why"]
    for f in facts:
        rc = f.get("root_cause")
        if rc:
            segs = ", ".join(f"{s['segment']} ({s['before']} -> {s['now']})" for s in rc["segments"])
            lines.append(f"- **{f['metric']}** - localized in {rc['dimension']}: {segs}. Together they make "
                         f"{rc['together_they_make']}, while normally being {rc['while_normally_being']}.")
            if f.get("drill_down"):
                dd = f["drill_down"]
                lines.append(f"  - Within {dd['within']}, mainly {dd['dimension']}: "
                             + ", ".join(s["segment"] for s in dd["segments"]) + ".")
        else:
            lines.append(f"- **{f['metric']}** - broad-based: no single segment explains it; the whole "
                         "business moved. Likely a platform-wide or external cause.")
        for d in f.get("drivers", []):
            lines.append(f"  - Driver: {d}")
    lines += ["", "### What happens next"]
    for f in facts:
        if f.get("forecast_next_4_weeks"):
            lines.append(f"- {f['metric']} if nothing changes: {f['forecast_next_4_weeks'][0]}")
    lines += ["", "### Recommended actions"]
    for i, a in enumerate(actions, 1):
        lines.append(f"{i}. **[{a['priority']}]** {a['action']} _(owner: {a['owner']})_")
    lines += ["", "### Confidence & caveats",
              "- Root causes are statistical attributions from the data; confirm with the owning team.",
              "- Written by the offline template (no LLM)."]
    return "\n".join(lines)
