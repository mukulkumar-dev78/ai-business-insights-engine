"""Ask-the-analyst agent: answers follow-up questions by calling tools.

The LLM decides WHICH tool to call (trend, breakdown, investigation, or a
read-only SQL query in a sandbox); the tools do the maths. Every tool call is
returned with the answer, so a reviewer can see exactly how it was answered.
"""
from __future__ import annotations

import json

import pandas as pd

from .. import rootcause
from ..llm import LLM
from ..semantic import Dataset
from . import brief

MAX_STEPS = 6
TOOL_NAMES = {"metric_trend", "breakdown", "investigate", "run_sql"}


def _tools(ds: Dataset) -> list[dict]:
    metrics, dims = list(ds.metrics), list(ds.dimensions)
    return [
        {"type": "function", "function": {
            "name": "metric_trend", "description": "Weekly values of a metric, optionally filtered to one segment.",
            "parameters": {"type": "object", "properties": {
                "metric": {"type": "string", "enum": metrics},
                "dimension": {"type": "string", "enum": dims, "description": "optional filter dimension"},
                "segment": {"type": "string", "description": "optional filter value"},
                "last_n_weeks": {"type": "integer", "default": 12}},
                "required": ["metric"]}}},
        {"type": "function", "function": {
            "name": "breakdown", "description": "Compare one week with its normal baseline, split by a dimension. "
                                                "Shows each segment's before/now and share of the movement.",
            "parameters": {"type": "object", "properties": {
                "metric": {"type": "string", "enum": metrics},
                "dimension": {"type": "string", "enum": dims},
                "week": {"type": "string", "description": "YYYY-MM-DD (a Monday)"}},
                "required": ["metric", "dimension", "week"]}}},
        {"type": "function", "function": {
            "name": "investigate", "description": "Full root-cause investigation of a metric in a week.",
            "parameters": {"type": "object", "properties": {
                "metric": {"type": "string", "enum": metrics},
                "week": {"type": "string", "description": "YYYY-MM-DD (a Monday)"}},
                "required": ["metric", "week"]}}},
        {"type": "function", "function": {
            "name": "run_sql", "description": "Read-only DuckDB SQL over the table `fact` (one row per order). "
                                              "Use for questions the other tools cannot answer.",
            "parameters": {"type": "object", "properties": {"sql": {"type": "string"}},
                           "required": ["sql"]}}},
    ]


class QA:
    def __init__(self, ds: Dataset, llm: LLM | None = None):
        self.ds, self.llm = ds, llm or LLM()

    # ------------------------------------------------------------------ tools
    def metric_trend(self, metric, dimension=None, segment=None, last_n_weeks=12):
        flt = {dimension: segment} if dimension and segment else None
        s = self.ds.series(metric, flt).tail(int(last_n_weeks))
        return [{"week": str(w.date()), "value": self.ds.fmt(metric, v)} for w, v in zip(s["week"], s["value"])]

    def breakdown(self, metric, dimension, week):
        t, before, now = rootcause.contributions(self.ds, metric, dimension, week)
        rows = [{"segment": r.segment, "before": self.ds.fmt(metric, r.before), "now": self.ds.fmt(metric, r.now),
                 "share_of_movement": brief.pct(r.movement_share, False), "normal_size": brief.pct(r.size_share, False)}
                for r in t.head(8).itertuples()]
        return {"total_before": self.ds.fmt(metric, before), "total_now": self.ds.fmt(metric, now), "segments": rows}

    def investigate(self, metric, week):
        return brief.investigation_facts(self.ds, rootcause.investigate(self.ds, metric, week))

    def run_sql(self, sql):
        df = self.ds.run_sql(sql, limit=50)
        return json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))

    # ------------------------------------------------------------------ loop
    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        if not self.llm.available:
            return {"answer": "Ask mode needs an LLM key (set LLM_API_KEY). The dashboard and the weekly "
                              "investigation work without one.", "steps": []}
        system = (
            f"You are a data analyst for: {self.ds.description}\n"
            f"Data covers weeks {self.ds.weeks[0].date()} to {self.ds.weeks[-1].date()} (weeks start on Monday). "
            f"Currency {self.ds.currency}.\nMetrics (when writing SQL, use EXACTLY these definitions so "
            "your numbers match the dashboard):\n" + "\n".join(
                f"- {k} ({m.label}) = SUM({m.numerator})" + (f" / SUM({m.denominator})" if m.denominator else "")
                for k, m in self.ds.metrics.items())
            + "\nDimensions: " + "; ".join(f"{k} = {d.label}" for k, d in self.ds.dimensions.items())
            + f"\nTable `fact` columns: {self.ds.schema_text()}\n"
            "Rules: always get numbers from tools - never guess or do mental maths on large numbers. "
            "Prefer metric_trend / breakdown / investigate; use run_sql only when needed. "
            "When ranking segments by a rate, ignore segments too small to trust (fewer than 30 in the "
            "denominator), show the count next to each rate, and mention the cut-off. "
            "Answer in 2-6 short sentences or a small table, plain business language, and say which "
            "period the numbers cover. If the data cannot answer, say so.")
        msgs = [{"role": "system", "content": system}] + (history or []) + [{"role": "user", "content": question}]
        steps, tools = [], _tools(self.ds)
        for _ in range(MAX_STEPS):
            msg = self.llm.chat(msgs, tools=tools, temperature=0.1)
            calls = msg.tool_calls or []
            if not calls:
                return {"answer": msg.content or "", "steps": steps}
            # Echo the assistant turn back exactly as received: Gemini 3 attaches a
            # `thought_signature` to each tool call and rejects the next turn without it.
            turn = msg.model_dump(exclude_none=True)
            turn["content"] = msg.content or ""
            msgs.append(turn)
            for c in calls:
                args: dict = {}
                try:
                    if c.function.name not in TOOL_NAMES:
                        raise ValueError(f"Unknown tool {c.function.name}")
                    args = json.loads(c.function.arguments or "{}")
                    result = getattr(self, c.function.name)(**args)
                except Exception as e:                       # the agent sees the error and can fix its call
                    result = {"error": str(e)[:300]}
                steps.append({"tool": c.function.name, "args": args,
                              "result_preview": json.dumps(result, default=str)[:600]})
                msgs.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps(result, default=str)[:6000]})
        return {"answer": "I could not finish within the step limit; try a more specific question.", "steps": steps}
