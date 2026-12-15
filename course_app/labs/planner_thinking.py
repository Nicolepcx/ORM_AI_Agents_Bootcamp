"""
Day 2 · Session 3: planner thinking vs no-thinking, dense vs MoE.

Adapted from DAY_2_HANDS_ON_SESSION_3_planner_thinking.ipynb. The prompts, the Plan schema,
the parse / repair path and the `plan -> execute` graph are the notebook's. Like the notebook,
this lab uses the raw OpenAI SDK against OpenRouter (`chat.completions` + `extra_body`).

Differences from the notebook: the client and the call budget are passed in (one shared key,
every request is counted), the planner budget is 4096 tokens instead of 8192, and the retired
`qwen/qwen3-max-thinking` is replaced by its successor.
"""

import functools
import json
import re
import time
from typing import Any, Callable, NotRequired, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from openai import BadRequestError
from pydantic import BaseModel, Field

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# --- Models (OpenRouter slugs; see https://openrouter.ai/models) ---------------
PLANNER_MODEL_DENSE = "qwen/qwen3.6-27b"            # dense 27B, hybrid thinking
PLANNER_MODEL_MOE = "qwen/qwen3.6-35b-a3b"          # MoE 35B total / 3B active
PLANNER_MODEL_THINKING = "qwen/qwen3.8-max-0902"    # reasoning-first flagship (reasoning is mandatory)
EXECUTOR_MODEL = "openai/gpt-5.4-nano"              # cheap, fixed across experiments

# Reasoning tokens are billed as OUTPUT tokens, so a thinking planner needs headroom.
PLANNER_MAX_TOKENS = 4096      # the notebook uses 8192
EXECUTOR_MAX_TOKENS = 900
REPAIR_MAX_TOKENS = 2048
REQUEST_TIMEOUT_S = 90

TOPIC = "Design a short evaluation plan for a customer-support agent before production rollout."

REASONING_KEYS = ("effort", "max_tokens", "enabled", "exclude")
EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


# --- extra_body -> the OpenRouter `reasoning` object ---------------------------
def reasoning_body(
    effort: str | None = None,
    max_tokens: int | None = None,
    *,
    enabled: bool | None = None,
    exclude: bool = False,
) -> dict[str, Any]:
    """Build the `reasoning` block that OpenRouter expects inside `extra_body`.

    effort     : "max" | "xhigh" | "high" | "medium" | "low" | "minimal" | "none"
                 ("none" disables thinking; roughly 95/95/80/50/20/10 % of max_tokens)
    max_tokens : explicit thinking budget (Anthropic style; Qwen maps it to thinking_budget)
    enabled    : True  -> thinking on at the provider default effort
                 False -> thinking off
    exclude    : True  -> model still thinks, but the trace is not returned

    Pass `effort` OR `max_tokens`, never both.
    """
    if effort is not None and max_tokens is not None:
        raise ValueError("Pass effort OR max_tokens, not both.")
    cfg: dict[str, Any] = {}
    if effort is not None:
        cfg["effort"] = effort
    if max_tokens is not None:
        cfg["max_tokens"] = int(max_tokens)
    if enabled is not None:
        cfg["enabled"] = bool(enabled)
    if exclude:
        cfg["exclude"] = True
    return {"reasoning": cfg} if cfg else {}


# The two named policies of the notebook. These are what the editors in the lab start from.
THINKING_OFF_TEXT = 'THINKING_OFF = {"reasoning": {"enabled": False}}'
THINKING_ON_TEXT = 'THINKING_ON = {"reasoning": {"effort": "medium"}}'
THINKING_OFF: dict[str, Any] = reasoning_body(enabled=False)
THINKING_ON: dict[str, Any] = reasoning_body(effort="medium")

# The reasoning-first model always thinks (its default effort is "xhigh"). The lab runs it at "medium".
THINKING_MODEL_BODY: dict[str, Any] = reasoning_body(effort="medium")

# The executor is a GPT-5.x model, so it can think too. Keep it off: we want the
# planner to be the only thing that changes between runs.
EXECUTOR_EXTRA_BODY: dict[str, Any] = reasoning_body(enabled=False)

# Usage accounting returns cost + reasoning_tokens in `usage`.
USAGE_ACCOUNTING: dict[str, Any] = {"usage": {"include": True}}


def check_extra_body(value: Any) -> str | None:
    """Light validation of an edited `extra_body`. Returns an error message, or None if it is usable."""
    if not isinstance(value, dict):
        return "`extra_body` must be a dict, for example `{\"reasoning\": {\"effort\": \"low\"}}`."
    unknown_top = [k for k in value if k != "reasoning"]
    if unknown_top:
        return (f"Unknown key `{unknown_top[0]}`. In this lab `extra_body` holds one key, `\"reasoning\"` "
                "(or nothing at all: `{}` means the provider default).")
    if "reasoning" not in value:
        return None
    r = value["reasoning"]
    if not isinstance(r, dict):
        return "`\"reasoning\"` must be a dict, for example `{\"reasoning\": {\"enabled\": False}}`."
    unknown = [k for k in r if k not in REASONING_KEYS]
    if unknown:
        return f"Unknown reasoning key `{unknown[0]}`. Use: {', '.join(REASONING_KEYS)}."
    if "effort" in r and "max_tokens" in r:
        return "Use `effort` OR `max_tokens`, never both."
    if "effort" in r and r["effort"] not in EFFORTS:
        return f"`effort` must be one of: {', '.join(EFFORTS)}."
    if "max_tokens" in r:
        mt = r["max_tokens"]
        if isinstance(mt, bool) or not isinstance(mt, int) or not 1 <= mt <= PLANNER_MAX_TOKENS:
            return (f"`max_tokens` must be a whole number between 1 and {PLANNER_MAX_TOKENS} "
                    "(the planner's completion budget in this lab).")
    for flag in ("enabled", "exclude"):
        if flag in r and not isinstance(r[flag], bool):
            return f"`{flag}` must be `True` or `False`."
    return None


def merge_extra(*bodies: dict[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge extra_body dicts, one level deep for nested objects."""
    out: dict[str, Any] = {}
    for body in bodies:
        for key, val in (body or {}).items():
            if val is None:
                continue
            if isinstance(val, dict) and isinstance(out.get(key), dict):
                out[key] = {**out[key], **val}
            else:
                out[key] = val
    return out


def chat_create(client, budget, warnings: list[str] | None = None, **kwargs: Any):
    """chat.completions.create + two guardrails. Every request is charged to the session budget first.

    1. Not every model accepts every reasoning key (e.g. a model with mandatory
       reasoning rejects effort="none"). On a 400 we retry once without extra_body
       instead of killing the run.
    2. OpenRouter can return 200 with an `error` payload and no choices.
    """
    try:
        budget.charge(1)
        resp = client.chat.completions.create(**kwargs)
    except BadRequestError as err:
        if not kwargs.get("extra_body"):
            raise
        if warnings is not None:
            warnings.append(f"{kwargs.get('model')} rejected extra_body={kwargs['extra_body']}: "
                            f"{str(err)[:300]}. Retried without extra_body.")
        kwargs = {k: v for k, v in kwargs.items() if k != "extra_body"}
        budget.charge(1)
        resp = client.chat.completions.create(**kwargs)
    if not getattr(resp, "choices", None):
        raise RuntimeError(f"No choices returned: {getattr(resp, 'error', resp)}")
    return resp


# --- Which knobs does each model actually accept? -------------------------------
@functools.lru_cache(maxsize=1)
def _catalog() -> dict[str, dict]:
    """GET /api/v1/models once per server process. Only the `reasoning` block of each model is kept."""
    r = httpx.get(f"{OPENROUTER_BASE_URL}/models", timeout=60)
    r.raise_for_status()
    return {m.get("id", ""): {"reasoning": m.get("reasoning")} for m in r.json().get("data", [])}


def describe_reasoning(model_id: str) -> str:
    """What reasoning knobs does this model actually accept?"""
    m = _catalog().get(model_id)
    if m is None:
        return f"{model_id}: NOT in the catalog (check the slug)"
    r = m.get("reasoning")
    if not r:
        return f"{model_id}: no reasoning block -> non-reasoning model, omit extra_body"
    return (
        f"{model_id}: efforts={r.get('supported_efforts')} "
        f"default_effort={r.get('default_effort')} "
        f"on_by_default={r.get('default_enabled')} "
        f"supports_max_tokens={r.get('supports_max_tokens')} "
        f"mandatory={r.get('mandatory')}"
    )


def reasoning_rows() -> list[dict[str, Any]]:
    """The same lookup as `describe_reasoning`, as table rows for the four models of this lab."""
    roles = [("Dense planner", PLANNER_MODEL_DENSE), ("MoE planner", PLANNER_MODEL_MOE),
             ("Reasoning-first planner", PLANNER_MODEL_THINKING), ("Executor", EXECUTOR_MODEL)]
    rows = []
    for role, model_id in roles:
        m = _catalog().get(model_id)
        r = (m or {}).get("reasoning") or {}
        rows.append({
            "role": role,
            "model": model_id,
            "in catalog": m is not None,
            "supported efforts": ", ".join(map(str, r.get("supported_efforts") or [])) or "-",
            "default effort": str(r.get("default_effort") or "-"),
            "on by default": str(r.get("default_enabled")) if r else "-",
            "supports max_tokens": str(r.get("supports_max_tokens")) if r else "-",
            "mandatory": str(r.get("mandatory")) if r else "-",
        })
    return rows


# --- Plan schema + prompts ------------------------------------------------------
PLANNER_SYSTEM = """You are a planning component inside a larger workflow.
Given a user objective, output ONLY valid JSON (no markdown fences) with this shape:
{"goal_restated": str, "steps": [str, ...], "checklist": [str, ...], "risks": [str, ...]}
If you use internal reasoning or thinking tags, the final answer must still end with this JSON only.
Constraints:
- steps: 4-8 concrete ordered actions (each one line) for the USER objective.
- checklist: 3-6 verifiable completion checks.
- risks: 2-5 plausible failure modes.
JSON rules (critical): use straight ASCII double quotes only; escape internal " as \\"; no trailing commas;
no raw line breaks inside strings; avoid apostrophes in strings (write cannot not can't).
Do not add keys. Do not wrap in ```."""


class Plan(BaseModel):
    goal_restated: str = Field(..., min_length=8)
    steps: list[str] = Field(..., min_length=4, max_length=10)
    checklist: list[str] = Field(..., min_length=3, max_length=8)
    risks: list[str] = Field(..., min_length=2, max_length=8)


def _strip_json_fence(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        lines = s.split("\n")
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


_THINK_BLOCK = re.compile(r"<think>[\s\S]*?</think>", re.I)


def _strip_think_tags(s: str) -> str:
    """Drop Qwen / DeepSeek style think fences that some providers inline into content."""
    s = _THINK_BLOCK.sub("", s or "")
    if "</think>" in s:  # unclosed opening tag: keep everything after the close
        s = s.split("</think>", 1)[-1]
    return s.strip()


def _assistant_parts(msg: Any) -> tuple[str, str]:
    """Split an OpenRouter message into (visible content, reasoning trace).

    OpenRouter returns thinking in `message.reasoning` (alias `reasoning_content`)
    or, for structured traces, in `message.reasoning_details`. Some models leave
    `content` empty and put everything in the reasoning fields, so we keep both.
    """
    content_chunks: list[str] = []
    c = getattr(msg, "content", None)
    if isinstance(c, str) and c.strip():
        content_chunks.append(c.strip())
    elif isinstance(c, list):
        for part in c:
            if isinstance(part, dict) and part.get("type") == "text":
                t = (part.get("text") or "").strip()
                if t:
                    content_chunks.append(t)
            elif isinstance(part, str) and part.strip():
                content_chunks.append(part.strip())

    reasoning = ""
    for attr in ("reasoning", "reasoning_content"):
        r = getattr(msg, attr, None)
        if r:
            reasoning = str(r).strip()
            break
    if not reasoning:
        details = getattr(msg, "reasoning_details", None) or []
        texts: list[str] = []
        for d in details:
            if not isinstance(d, dict):
                d = d.model_dump() if hasattr(d, "model_dump") else {}
            t = d.get("text") or d.get("summary")
            if t:
                texts.append(str(t))
        reasoning = "\n".join(texts).strip()

    return "\n\n".join(content_chunks).strip(), reasoning


def _extract_first_json_object(s: str) -> str:
    s = _strip_think_tags(_strip_json_fence(s))
    i = s.find("{")
    if i == -1:
        return s
    depth = 0
    for j, ch in enumerate(s[i:], start=i):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[i: j + 1]
    return s


_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _relax_json_text(blob: str) -> str:
    s = blob.strip()
    s = (
        s.replace(chr(0x201C), '"')
        .replace(chr(0x201D), '"')
        .replace(chr(0x2019), "'")
    )
    s = _TRAILING_COMMA.sub(r"\1", s)
    return s


def parse_plan_from_model_text(raw: str) -> Plan:
    """Parse planner output: strict JSON first, then light repair + raw_decode scan."""
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Empty planner text (no content or reasoning to parse).")
    payload = _extract_first_json_object(raw)
    if not (payload or "").strip():
        raise ValueError("No JSON object found in planner text.")
    errors: list[str] = []
    for attempt, text in enumerate((payload, _relax_json_text(payload))):
        try:
            return Plan.model_validate_json(text)
        except Exception as e:  # noqa: BLE001
            errors.append(f"validate_json[{attempt}]: {e}")
        try:
            data = json.loads(text)
            return Plan.model_validate(data)
        except Exception as e:  # noqa: BLE001
            errors.append(f"json.loads[{attempt}]: {e}")
    dec = json.JSONDecoder()
    s = _relax_json_text(payload)
    i = 0
    while True:
        j = s.find("{", i)
        if j == -1:
            break
        try:
            obj, _end = dec.raw_decode(s, j)
            return Plan.model_validate(obj)
        except Exception as e:  # noqa: BLE001
            errors.append(f"raw_decode@{j}: {e}")
            i = j + 1
    raise ValueError("Could not parse Plan JSON. Last errors: " + " | ".join(errors[-6:]))


def plan_quality_score(p: Plan) -> dict[str, Any]:
    """Cheap automatic signals (not ground-truth quality)."""
    steps_lower = [x.strip().lower() for x in p.steps if x.strip()]
    dup = len(steps_lower) - len(set(steps_lower))
    return {
        "n_steps": len(p.steps),
        "n_checklist": len(p.checklist),
        "n_risks": len(p.risks),
        "duplicate_steps": dup,
        "avg_step_len": round(sum(len(s) for s in p.steps) / max(len(p.steps), 1), 1),
    }


def usage_dict(resp: Any) -> dict[str, Any] | None:
    u = getattr(resp, "usage", None)
    if u is None:
        return None
    return u.model_dump() if hasattr(u, "model_dump") else dict(u)


def usage_highlights(usage: dict[str, Any] | None) -> dict[str, Any]:
    """Pull the two numbers that make thinking visible: reasoning tokens and cost."""
    if not usage:
        return {}
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": reasoning_tokens,
        "cost_usd": usage.get("cost"),
    }


REPAIR_SYSTEM = """You output ONLY one JSON object (no markdown).
Keys exactly: goal_restated, steps, checklist, risks.
- goal_restated: one sentence restating the USER objective from the prompt.
- steps: 4-8 strings. Each step must be a real action for that objective (e.g. define metrics, run pilot).
  Do NOT put meta text in steps (no "fix JSON", "remove markdown", or "output only").
- checklist: 3-6 verifiable checks. risks: 2-5 strings.
Use ASCII double quotes and valid JSON escapes."""


def call_planner(
    client,
    budget,
    topic: str,
    *,
    model: str,
    extra_body: dict[str, Any] | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> tuple[Plan, dict[str, Any]]:
    """Returns parsed plan + metadata (latency, usage, reasoning trace). At most one repair call."""
    mt = max_tokens if max_tokens is not None else PLANNER_MAX_TOKENS
    body = merge_extra(extra_body, USAGE_ACCOUNTING)
    warnings: list[str] = []
    t0 = time.perf_counter()
    create_kw: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": mt,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": topic},
        ],
    }
    if body:
        create_kw["extra_body"] = body
    resp = chat_create(client, budget, warnings, **create_kw)
    msg = resp.choices[0].message
    content, reasoning = _assistant_parts(msg)

    # Try the visible answer first; only fall back to the thinking trace if the
    # model put its JSON in there (happens when max_tokens cuts the answer short).
    candidates = [t for t in (content, f"{content}\n\n{reasoning}".strip(), reasoning) if t.strip()]
    meta: dict[str, Any] = {"json_repair_used": False}
    plan: Plan | None = None
    for cand in candidates:
        try:
            plan = parse_plan_from_model_text(cand)
            break
        except ValueError:
            continue

    if plan is None:
        raw = content or reasoning
        blob = raw if raw.strip() else str(msg)[:12000]
        fix_user = (
            f"USER OBJECTIVE:\n{topic}\n\n"
            f"PLANNER MODEL OUTPUT (may be broken or mixed with thinking):\n{blob[:12000]}"
        )
        fix_kw: dict[str, Any] = {
            "model": EXECUTOR_MODEL,
            "temperature": 0,
            "max_tokens": REPAIR_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": REPAIR_SYSTEM},
                {"role": "user", "content": fix_user},
            ],
            "extra_body": merge_extra(EXECUTOR_EXTRA_BODY, USAGE_ACCOUNTING),
        }
        fix = chat_create(client, budget, warnings, **fix_kw)
        raw2, reasoning2 = _assistant_parts(fix.choices[0].message)
        try:
            plan = parse_plan_from_model_text(raw2 or reasoning2)
        except ValueError as err2:
            hint = (blob[:500] + "...") if blob else "(empty content and reasoning)"
            raise ValueError(
                "Planner output was not valid JSON even after repair pass. "
                f"Planner text (head): {hint}"
            ) from err2
        meta["json_repair_used"] = True

    wall_s = time.perf_counter() - t0
    usage = usage_dict(resp)
    meta.update(
        {
            "wall_s": round(wall_s, 4),
            "usage": usage,
            "usage_head": usage_highlights(usage),
            "finish_reason": getattr(resp.choices[0], "finish_reason", None),
            "raw_head": content[:400] + ("..." if len(content) > 400 else ""),
            "reasoning": reasoning[:6000] or None,
            "reasoning_chars": len(reasoning),
            "warnings": warnings,
        }
    )
    return plan, meta


# --- LangGraph workflow: plan -> execute ----------------------------------------
class WorkflowState(TypedDict):
    topic: str
    planner_model: str
    planner_label: str
    planner_extra_body: NotRequired[dict[str, Any]]
    plan: NotRequired[dict]
    plan_meta: NotRequired[dict]
    execution: NotRequired[str]
    execute_meta: NotRequired[dict]
    timings: NotRequired[dict[str, float]]


def build_app(client, budget):
    """The notebook's two-node graph. `client` is the OpenAI SDK client on OpenRouter, `budget` counts requests."""

    def node_plan(state: WorkflowState) -> dict:
        extra = dict(state.get("planner_extra_body") or {})
        plan, meta = call_planner(
            client,
            budget,
            state["topic"],
            model=state["planner_model"],
            extra_body=extra,
        )
        tim = dict(state.get("timings") or {})
        tim["plan_llm_s"] = float(meta["wall_s"])
        return {
            "plan": plan.model_dump(),
            "plan_meta": meta,
            "timings": tim,
        }

    def node_execute(state: WorkflowState) -> dict:
        t0 = time.perf_counter()
        user = (
            f"Planner label: {state['planner_label']}\n"
            f"Objective:\n{state['topic']}\n\n"
            f"Structured plan (JSON):\n{json.dumps(state['plan'], ensure_ascii=False)}\n\n"
            "Write a concise Markdown brief: ## Summary, ## Recommended order, ## Watchouts. "
            "Do not change the plan JSON; interpret it."
        )
        exec_kw: dict[str, Any] = {
            "model": EXECUTOR_MODEL,
            "temperature": 0.3,
            "max_tokens": EXECUTOR_MAX_TOKENS,
            "messages": [{"role": "user", "content": user}],
            # Executor thinking stays OFF so that differences trace back to the planner.
            "extra_body": merge_extra(EXECUTOR_EXTRA_BODY, USAGE_ACCOUNTING),
        }
        resp = chat_create(client, budget, None, **exec_kw)
        wall_s = time.perf_counter() - t0
        text = (resp.choices[0].message.content or "").strip()
        usage = usage_dict(resp)
        tim = dict(state.get("timings") or {})
        tim["execute_llm_s"] = round(wall_s, 4)
        return {
            "execution": text,
            "execute_meta": {
                "wall_s": tim["execute_llm_s"],
                "usage": usage,
                "usage_head": usage_highlights(usage),
            },
            "timings": tim,
        }

    g = StateGraph(WorkflowState)
    g.add_node("plan", node_plan)
    g.add_node("execute", node_execute)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", END)
    return g.compile()


def run_labeled(app, topic: str, label: str, planner_model: str, extra: dict[str, Any] | None,
                on_step: Callable[[str, dict], None] | None = None) -> dict:
    """One labelled run of the workflow. `on_step(node, update)` is called after each node, for live progress."""
    t_wall0 = time.perf_counter()
    out: dict[str, Any] = {}
    for update in app.stream(
        {
            "topic": topic,
            "planner_model": planner_model,
            "planner_label": label,
            "planner_extra_body": extra or {},
        },
        stream_mode="updates",
    ):
        for node, payload in update.items():
            out.update(payload or {})
            if on_step:
                on_step(node, payload or {})
    wall = time.perf_counter() - t_wall0
    plan = Plan.model_validate(out["plan"])
    score = plan_quality_score(plan)
    return {
        "label": label,
        "planner_model": planner_model,
        "extra_body": extra or {},
        "wall_total_s": round(wall, 4),
        "timings": out.get("timings") or {},
        "quality": score,
        "plan": out["plan"],
        "plan_meta": out.get("plan_meta") or {},
        "execution": (out.get("execution") or "")[:4000],
    }


def summary_row(r: dict) -> dict[str, Any]:
    """One line of the comparison table."""
    head = r["plan_meta"].get("usage_head") or {}
    return {
        "label": r["label"],
        "planner": r["planner_model"],
        "extra_body": json.dumps(r["extra_body"]) if r["extra_body"] else "{}",
        "plan_s": round(r["timings"].get("plan_llm_s", 0.0), 1),
        "wall_total_s": round(r["wall_total_s"], 1),
        "reasoning_tokens": head.get("reasoning_tokens"),
        "completion_tokens": head.get("completion_tokens"),
        "cost_usd": head.get("cost_usd"),
        "finish": r["plan_meta"].get("finish_reason"),
        "repair": r["plan_meta"].get("json_repair_used"),
        **r["quality"],
    }
