# AI Business Insights Engine

**A multi-agent AI system that watches a business's KPIs, finds out *why* a number moved, and writes the manager a one-page memo, in seconds rather than the day or two an analyst usually spends drilling down.**

> "Revenue fell 42% last week. Why?" When a manager asks this, an analyst usually spends a day or two slicing the data by region, product, channel and customer type. This project automates that loop and **measures how often it gets the answer right.**

**[Live demo](https://ai-business-insights-engine.streamlit.app/)** · [How it works](#how-it-works) · [Proof it works](#proof-it-works-measured-not-claimed) · [Run locally](#run-locally)

![Investigation for Black Friday 2017: the AI memo with every number verified, next to the seven agent steps that produced it](docs/investigation.png)

<details><summary>Overview screen</summary>

![Weekly KPIs with alerts, the revenue trend against its normal range, and segment-level problems](docs/overview.png)

</details>

---

## What it does

| Agent | Job | How |
|---|---|---|
| **Monitor** | Spot unusual weeks in every KPI, *and* problems hidden inside the totals | Robust z-score (median/MAD) with anomaly masking; **Deep Scan** checks every segment against its own history |
| **Triage** 🧠 | Decide what is worth a manager's attention | LLM ranks the candidates; falls back to a severity ranking if no LLM is available |
| **Investigator** | Find *where* the change happened and *why* | Exact mix/rate decomposition plus "excess concentration" scoring (Adtributor-style), weighted by surprise, with a hierarchy rule and a drill-down |
| **Forecaster** | "What happens if nothing changes?" | Damped-trend exponential smoothing, 80% interval |
| **Advisor** 🧠 | Concrete, prioritized actions | LLM, grounded only in the fact sheet |
| **Writer** 🧠 | One-page executive memo | LLM writes from the fact sheet and is not allowed to compute numbers |
| **Verifier** 🛡️ | Hallucination guard | Rejects any memo containing a number that is not in the fact sheet, then retries or falls back to a template |

There is also **Ask the analyst**, a tool-calling agent that answers follow-up questions using trend, breakdown, investigation and **sandboxed read-only SQL** tools, and shows every tool call it made.

### Real findings on real data (no planting)

| Week | What the analyst found |
|---|---|
| 2017-11-20 (Black Friday) | Orders roughly tripled (+208% vs normal). Late deliveries jumped from 5.6% to 19.4%, and 1–2 star reviews rose from 12.8% to 21.8%. The two metrics historically move together (correlation ~0.84). |
| 2017-08-28 | Revenue +55%, driven by **one new seller** (state BA) who went from R$270 to R$54,309 in one week. 83% of the change came from order value, not order count. |
| 2018-05-21 | Revenue −42%, **broad-based**: no region, category or payment type explains it, and orders (not basket size) drove 100% of it. The analyst says so and lists platform-wide or external causes to check instead of inventing one. |
| UCI 2011-01-17 | Cancellations jumped from 2% to 38%, and **98% came from one product** (a single £77k order of storage jars that was placed and then cancelled). |

---

## Proof it works: measured, not claimed

Most "AI analyst" demos never show they are right. Here **known problems are planted into the real data** and the system is scored on whether it finds them:

- **segment drop**: 50–95% of one segment's orders vanish (any of 6 dimensions; at least 12% impact on total revenue)
- **segment late**: one segment's deliveries turn late (at least +3 points on the total late rate)
- **broad drop**: 25–50% of *all* orders vanish, so the correct answer is "no single cause"

Thresholds were tuned on a **dev** set of scenarios. The numbers below come from a separate **test** set (different random seed) that was never used for tuning.

| Metric (test set, 60 scenarios) | Result |
|---|---|
| Root cause correct (top-1) | **78%** |
| Problems detected | **83%** (totals alone: 28%; Deep Scan adds the rest) |
| "Broad-based" correctly recognized | **100%** |
| False alarms on normal weeks | ~0.3 KPI alerts and ~1.7 segment alerts per week |

The harness also **found and drove fixes for real bugs**, all documented in the code:
1. *Baseline contamination*: one incident inflated the "normal noise" and hid the next one. Fixed with anomaly masking.
2. *Growth cascade*: masking made a fast-growing business look permanently anomalous. Fixed with a level-shift rule.
3. *Offsetting moves*: a −R$31k drop in one payment type was half-hidden by +R$20k organic growth in another. Fixed by scoring on gross movement instead of net.
4. *Brand-new segments* (a first-time product or seller) had no history and were ignored. They now count as maximally surprising.

Reproduce: `python -m eval.plant --split test --n 60`

---

## How it works

```mermaid
flowchart LR
    D[(Business data<br/>+ YAML semantic layer)] --> M[Monitor<br/>robust z + deep scan]
    M --> T[Triage 🧠]
    T -->|nothing unusual| W
    T --> I[Investigator<br/>mix/rate + excess concentration]
    I --> F[Forecaster<br/>damped exp. smoothing]
    F --> A[Advisor 🧠]
    A --> W[Writer 🧠]
    W --> V{Verifier 🛡️<br/>numbers traced?}
    V -->|no, retry| W
    V -->|yes| R[Memo]
```

**Key design decisions**

- **The LLM never does the maths.** All statistics are deterministic (Python and DuckDB). The LLM plans, explains and writes from a pre-formatted fact sheet, so every claim can be audited.
- **Domain-agnostic semantic layer.** Every metric is `SUM(numerator) / SUM(denominator)` and is declared in one YAML file together with the dimensions and their hierarchy. That single form lets one engine decompose *any* metric (revenue, AOV, late-delivery rate) into "where" and "why". **The same code runs on two unrelated businesses** (a Brazilian marketplace and a UK gift wholesaler). Only the YAML differs.
- **Honest "I don't know".** If no segment explains the change more than its normal size, the verdict is *broad-based*. It does not invent a weak root cause.
- **Root-cause scoring in one sentence:** *"Sellers from state BA are normally <1% of revenue but made 71% of this week's jump: about 70 points of excess concentration."* (a real finding, week of 2017-08-28) Scores are discounted when a segment swings like this every week (surprise weighting), and the simpler parent level wins ties (region beats state).
- **Safe agent SQL.** Model-written SQL runs as a single SELECT on a sandboxed DuckDB connection with file-system access disabled and its configuration locked. Writes, file reads and setting changes are blocked; the unit tests check this.
- **Built to survive free tiers.** The LLM client walks an ordered model list (switching immediately when a model is retired or its quota is used up), and featured weeks ship with saved AI runs (`scripts/build_demo.py`). With no API key at all, every LLM agent falls back to a deterministic template, so the demo never breaks.
- **"Where", not "why".** The prompts tell the LLM that the facts show *where* a change is concentrated, so any explanation must be written as a hypothesis to check, and the first recommended action is to confirm the cause. (Added after live testing, when an early memo claimed an unproven "product defect".)
- **Runs on a 2-core laptop with 4 GB RAM.** DuckDB and Parquet do the work, the slow inner loop is pure Python (about 50× faster than `np.median` on 8 values), and the data is pre-aggregated where sums allow it (UCI: 1M lines become a 0.4 MB cube with no information lost).

## Tech stack

Python · DuckDB · pandas · statsmodels · LangGraph · OpenAI-compatible LLM API (Gemini / Groq / OpenRouter free tiers) · Streamlit · Plotly · pytest

## Run locally

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_data.py                     # optional: only needed to rebuild data/processed
streamlit run app/streamlit_app.py
```

Optional live AI: create a `.env` file (git-ignored):
```
LLM_PROVIDER=gemini          # or groq / openrouter
LLM_API_KEY=your-key
# LLM_MODEL=...              # optional override
```

Tests: `pytest` (11 tests on a synthetic shop where the right answer is known by construction).

## Project structure

```
analyst/
  semantic.py      # YAML semantic layer -> safe DuckDB queries, SQL sandbox
  detect.py        # Monitor: robust z-score, masking, level shifts, deep scan
  rootcause.py     # Investigator: mix/rate decomposition, excess concentration, drill-down, drivers
  forecast.py      # Forecaster
  llm.py           # provider-agnostic LLM client with retries
  agents/
    pipeline.py    # LangGraph multi-agent graph + offline fallbacks
    brief.py       # fact sheet + hallucination guard
    qa.py          # tool-calling Q&A agent
config/            # olist.yaml, uci_retail.yaml - the only business-specific files
eval/plant.py      # planted-anomaly evaluation harness (dev/test split)
app/               # Streamlit app
scripts/           # data download + preparation
tests/             # unit tests
```

## Limitations (known and documented)

- Attribution is **statistical**, not causal: it says *where* the change is concentrated, and a human confirms *why* with the owning team.
- Weekly grain only. Very noisy weeks (holidays) reduce accuracy; most test misses are mid-sized payment-type drops in volatile weeks.
- Olist assigns each order the category and seller of its most expensive item (about 10% of orders have more than one item). The public dataset includes only orders that have reviews.
- The free LLM tiers change their limits often. The app degrades to template memos instead of failing.

## Data & licences

- **Olist Brazilian E-Commerce Public Dataset**: real, anonymized marketplace data, 2017–2018. CC BY-NC-SA 4.0 (non-commercial use; this derived data is shared under the same licence).
- **UCI Online Retail II**: real transactions of a UK online retailer, 2009–2011. CC BY 4.0. Chen, D. (2019), UCI Machine Learning Repository.
