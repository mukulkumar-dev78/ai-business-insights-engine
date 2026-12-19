"""Pre-compute AI memos for the featured weeks, so the public demo shows real LLM
output even when the free-tier quota is exhausted (the statistics still run live).

    python scripts/build_demo.py        # needs LLM_API_KEY
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.agents.pipeline import Analyst  # noqa: E402
from analyst.llm import LLM  # noqa: E402
from analyst.semantic import Dataset  # noqa: E402

FEATURED = {
    "config/olist.yaml": ["2017-08-28", "2017-11-20", "2018-02-26", "2018-05-21", "2018-08-13"],
    "config/uci_retail.yaml": ["2011-01-17", "2011-11-28"],
}
OUT = ROOT / "data" / "demo_runs"


def main() -> None:
    llm = LLM()
    if not llm.available:
        sys.exit("Set LLM_API_KEY first.")
    OUT.mkdir(parents=True, exist_ok=True)
    for cfg, weeks in FEATURED.items():
        ds = Dataset(cfg)
        analyst = Analyst(ds, llm)
        for w in weeks:
            t = time.time()
            state = analyst.run(w)
            rec = {"week": w, "dataset": ds.name, "model": f"{llm.provider}/{llm.model}",
                   "generated_on": str(date.today()), "memo": state["memo"],
                   "memo_source": state["memo_source"], "verifier": state.get("verifier"),
                   "trace": state["trace"]}
            (OUT / f"{Path(cfg).stem}_{w}.json").write_text(json.dumps(rec, indent=1, default=str,
                                                                       ensure_ascii=False), encoding="utf-8")
            print(f"{Path(cfg).stem} {w}: {state['memo_source']}, verifier={state.get('verifier')}, "
                  f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
