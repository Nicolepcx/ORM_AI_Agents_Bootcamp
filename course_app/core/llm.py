"""
OpenRouter access for the lab pages, with spend guards.

Env vars (or course_app/.env, loaded like the notebooks' `load_dotenv()`):
  OPENROUTER_API_KEY       required for LLM pages; keep it server-side only
  LLM_MAX_CALLS_SESSION    max model calls per browser session (default 400)
  LLM_MAX_CALLS_TOTAL      max model calls per server process (default 30000)

Every model call in a lab goes through `chat_model()` (LangChain) or `charge()` +
`client()` (raw OpenAI SDK), so both are counted against the same budget.
The hard safety net is still the credit limit on the OpenRouter key itself.
"""

import functools
import os
import threading
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# The course default. The notebooks call OpenAI directly (gpt-5.4-nano / -mini);
# in the lab everything runs through OpenRouter on one key.
MODEL_DEFAULT = "openai/gpt-6-luna-pro"
MODEL_SMALL = "openai/gpt-6-luna"
EMBED_MODEL = "qwen/qwen3-embedding-4b"


class BudgetExceeded(RuntimeError):
    pass


class _GlobalCounter:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0


# Module-level, so it is shared by every session of this server process and usable from any thread.
_GLOBAL = _GlobalCounter()


def _global_counter() -> _GlobalCounter:
    return _GLOBAL


class Budget:
    """Per-browser-session call counter. A plain object, so graph worker threads can use it."""

    def __init__(self, per_session: int, total: int, counter: _GlobalCounter):
        self.per_session, self.total, self.counter = per_session, total, counter
        self.used = 0
        self.lock = threading.Lock()

    def charge(self, n: int = 1) -> None:
        with self.lock:
            if self.used + n > self.per_session:
                raise BudgetExceeded("You've used this session's share of model calls. Thanks for experimenting!")
            with self.counter.lock:
                if self.counter.calls + n > self.total:
                    raise BudgetExceeded("The lab has reached its model-call limit for today.")
                self.counter.calls += n
            self.used += n


def budget() -> Budget:
    """This session's budget. Call from the page script (it touches session state)."""
    if "llm_budget" not in st.session_state:
        st.session_state.llm_budget = Budget(
            int(os.getenv("LLM_MAX_CALLS_SESSION", "400")),
            int(os.getenv("LLM_MAX_CALLS_TOTAL", "30000")),
            _global_counter(),
        )
    return st.session_state.llm_budget


def charge(n: int = 1) -> None:
    budget().charge(n)


class _BudgetCallback(BaseCallbackHandler):
    """Counts every LangChain model call. `raise_error` makes a spent budget stop the run."""

    raise_error = True

    def __init__(self, b: Budget):
        self.b = b

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self.b.charge(1)

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        self.b.charge(1)


def is_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


@functools.lru_cache(maxsize=1)
def client() -> OpenAI:
    """One OpenAI-compatible client pointed at OpenRouter, shared by all sessions (thread-safe)."""
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"], timeout=120, max_retries=2)


def chat_model(model: str = MODEL_DEFAULT, *, temperature: float | None = None, reasoning: str | None = "low",
               max_tokens: int | None = None, **kwargs: Any) -> ChatOpenAI:
    """
    A LangChain chat model on OpenRouter, wired to this session's call budget.
    Call from the page script (main thread); the returned model can be used anywhere.

    `reasoning` is OpenRouter's normalised effort ("none", "low", "medium", "high"); None leaves the provider default.
    """
    extra_body = dict(kwargs.pop("extra_body", {}) or {})
    if reasoning is not None and "reasoning" not in extra_body:
        extra_body["reasoning"] = {"effort": reasoning}
    params: dict[str, Any] = dict(
        model=model,
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=120,
        max_retries=2,
        callbacks=[_BudgetCallback(budget())],
        extra_body=extra_body or None,
        **kwargs,
    )
    if temperature is not None:
        params["temperature"] = temperature
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    return ChatOpenAI(**params)


def needs_key() -> bool:
    """Render the standard notice and return True if the page can't call models."""
    if is_configured():
        return False
    st.error("This page needs the instructor's OpenRouter key, which isn't configured on the server yet.")
    return True
