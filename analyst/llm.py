"""Thin, provider-agnostic LLM client (any OpenAI-compatible endpoint).

Config via environment variables (or Streamlit secrets with the same names):
  LLM_PROVIDER = gemini | groq | openrouter     (default: gemini)
  LLM_API_KEY  = your key                       (no key -> offline mode)
  LLM_MODEL    = optional model override

Design rule: the LLM never computes numbers. All statistics come from the
deterministic engines; the LLM plans, explains and writes. That keeps answers
auditable and keeps free-tier usage to a handful of calls per investigation.
"""
from __future__ import annotations

import json
import os
import re
import time

PROVIDERS = {
    # Free-tier model names change often, so each provider has an ordered fallback list:
    # if a model is retired (404) or overloaded (429/503), the next one is tried.
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "models": ["gemini-flash-latest", "gemini-3-flash-preview", "gemini-3.1-flash-lite"]},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "models": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1",
                   "models": ["meta-llama/llama-3.3-70b-instruct:free"]},
}


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from the project's .env (git-ignored) into the environment."""
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _setting(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    if val:
        return val
    try:                                   # Streamlit Cloud secrets, if running there
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


class LLM:
    def __init__(self):
        self.provider = (_setting("LLM_PROVIDER", "gemini") or "gemini").lower()
        self.api_key = _setting("LLM_API_KEY")
        spec = PROVIDERS.get(self.provider, PROVIDERS["gemini"])
        override = _setting("LLM_MODEL")
        self.models = [override] if override else list(spec["models"])
        self.model = self.models[0]
        self.base_url = spec["base_url"]
        self.calls = 0
        self._client = None
        if self.api_key:
            from openai import OpenAI
            # max_retries=0: the library's own hidden retries honour long Retry-After waits
            # (minutes on an exhausted free quota); we handle retries and fallbacks ourselves.
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=60, max_retries=0)

    @property
    def available(self) -> bool:
        return self._client is not None

    def chat(self, messages: list[dict], tools: list | None = None, temperature: float = 0.2,
             json_mode: bool = False, retries: int = 2):
        """One chat completion. Returns the message object (may contain tool_calls)."""
        if not self.available:
            raise RuntimeError("No LLM_API_KEY configured (offline mode).")
        kwargs = {"messages": messages, "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last = None
        # current model first, then the fallbacks
        order = [self.model] + [m for m in self.models if m != self.model]
        for model in order:
            for attempt in range(retries + 1):
                try:
                    self.calls += 1
                    msg = self._client.chat.completions.create(model=model, **kwargs).choices[0].message
                    self.model = model                  # stick with the model that works
                    return msg
                except Exception as e:
                    last = e
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 403):         # bad request / bad key: retrying will not help
                        raise RuntimeError(f"LLM call failed: {e}") from e
                    if code in (404, 429):              # model retired / its free quota is used up
                        break                           # -> switch to the next model immediately
                    if attempt < retries:               # 503/timeouts -> brief back-off, then retry
                        time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM call failed on all models: {last}")

    def json(self, system: str, user: str) -> dict:
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        json_mode=True)
        return parse_json(msg.content or "")


def parse_json(text: str) -> dict:
    """Parse JSON even if the model wrapped it in ```json fences."""
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)
