"""
Day 1 · Session 5: exchange a communication pattern.

Adapted from DAY_1_HANDS_ON_SESSION_5_communication_patterns_exchange.ipynb. Same topology
(researcher, planner, writer), same task library, same schemas and prompts. What differs:
  - the model is passed in (OpenRouter, see core/llm.py) instead of being a global `LLM`
  - the event-driven run delivers events through a small subscription table, so the lab can
    show who received which event. With the default table every agent gets exactly the
    context it gets in the notebook.
"""

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

AGENTS = ("researcher", "planner", "writer")
EVENT_TYPES = ("research_ready", "plan_ready", "draft_ready")
TASK_TYPE = "strategic_planning"   # the notebook's default; change to creative_writing or research_synthesis

# Who listens to which event type. This is the literal you edit in the lab.
DEFAULT_SUBSCRIPTIONS = '''\
SUBSCRIPTIONS = {
    "planner": ["research_ready"],
    "writer": ["research_ready", "plan_ready"],
}
'''
BROKEN_SUBSCRIPTIONS = DEFAULT_SUBSCRIPTIONS.replace('"planner": ["research_ready"]', '"planner": ["research_rdy"]')


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def now_ts() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jdump(x: Any) -> str:
    if isinstance(x, BaseModel):
        return x.model_dump_json(indent=2)
    return json.dumps(x, indent=2, default=str)


def payload_chars(x: Any) -> int:
    return len(jdump(x))


# ---------------------------------------------------------------- shared topology
TASK_LIBRARY: dict[str, dict[str, Any]] = {
    "creative_writing": {
        "objective": "Draft a short campaign narrative for a climate-tech startup launch.",
        "constraints": [
            "Use a persuasive but concrete tone.",
            "Keep it under 180 words.",
            "Include one measurable outcome.",
        ],
        "acceptance_criteria": [
            "Narrative is coherent and specific.",
            "No unsupported claims.",
        ],
    },
    "strategic_planning": {
        "objective": "Propose a 30-day rollout plan for an internal AI assistant.",
        "constraints": [
            "Max 5 plan steps.",
            "Must include risk controls.",
            "Assume limited engineering bandwidth.",
        ],
        "acceptance_criteria": [
            "Plan is executable.",
            "Dependencies and risks are explicit.",
        ],
    },
    "research_synthesis": {
        "objective": "Synthesize trade-offs between open-source and managed vector databases.",
        "constraints": [
            "Focus on cost, reliability, and operational complexity.",
            "Do not assume hidden benchmarks.",
            "Keep synthesis under 220 words.",
        ],
        "acceptance_criteria": [
            "Balanced comparison.",
            "Decision guidance included.",
        ],
    },
}


class WorkBrief(BaseModel):
    work_id: str
    task_type: Literal["creative_writing", "strategic_planning", "research_synthesis"]
    objective: str
    constraints: list[str]
    acceptance_criteria: list[str]


class ResearchOutput(BaseModel):
    key_findings: list[str]
    uncertainties: list[str]
    source_quality: Literal["low", "medium", "high"]


class PlanOutput(BaseModel):
    strategy_steps: list[str]
    risks: list[str]
    success_signal: str


class WriterOutput(BaseModel):
    final_text: str
    checklist: list[str]


def make_brief(task_type: str) -> WorkBrief:
    task = TASK_LIBRARY[task_type]
    return WorkBrief(
        work_id=new_id("work"),
        task_type=task_type,
        objective=task["objective"],
        constraints=task["constraints"],
        acceptance_criteria=task["acceptance_criteria"],
    )


# ---------------------------------------------------------------- Protocol A: shared memory (blackboard)
class BlackboardEntry(BaseModel):
    entry_id: str
    author: str
    kind: Literal["research", "plan", "draft", "note"]
    content: dict[str, Any]
    ts: str


class BlackboardState(BaseModel):
    brief: WorkBrief
    entries: list[BlackboardEntry] = Field(default_factory=list)
    revision: int = 0


def run_shared_memory(brief: WorkBrief, LLM, on_step: Callable[[str, int], None] | None = None) -> dict[str, Any]:
    """All agents read and write one central board. `on_step(agent, context_chars)` reports progress."""
    researcher = LLM.with_structured_output(ResearchOutput)
    planner = LLM.with_structured_output(PlanOutput)
    writer = LLM.with_structured_output(WriterOutput)

    board = BlackboardState(brief=brief)
    context_log: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def step(agent: str, context: dict[str, Any]) -> None:
        context_log.append({"agent": agent, "chars": payload_chars(context)})
        if on_step:
            on_step(agent, context_log[-1]["chars"])

    researcher_context = {
        "brief": brief.model_dump(),
        "board": board.model_dump(),
    }
    r = researcher.invoke(
        f"You are the researcher. Return structured output only.\n\nContext:\n{jdump(researcher_context)}"
    )
    board.entries.append(
        BlackboardEntry(
            entry_id=new_id("bb"),
            author="researcher",
            kind="research",
            content=r.model_dump(),
            ts=now_ts(),
        )
    )
    board.revision += 1
    step("researcher", researcher_context)

    planner_context = {
        "brief": brief.model_dump(),
        "board": board.model_dump(),
    }
    p = planner.invoke(
        f"You are the planner. Use the latest research from the board. Return structured output only.\n\nContext:\n{jdump(planner_context)}"
    )
    board.entries.append(
        BlackboardEntry(
            entry_id=new_id("bb"),
            author="planner",
            kind="plan",
            content=p.model_dump(),
            ts=now_ts(),
        )
    )
    board.revision += 1
    step("planner", planner_context)

    writer_context = {
        "brief": brief.model_dump(),
        "board": board.model_dump(),
    }
    w = writer.invoke(
        f"You are the writer. Build final output from the board content. Return structured output only.\n\nContext:\n{jdump(writer_context)}"
    )
    board.entries.append(
        BlackboardEntry(
            entry_id=new_id("bb"),
            author="writer",
            kind="draft",
            content=w.model_dump(),
            ts=now_ts(),
        )
    )
    board.revision += 1
    step("writer", writer_context)

    return {
        "protocol": "shared_memory",
        "task_type": brief.task_type,
        "board": board,
        "final": w,
        "context_log": context_log,
        "total_context_chars": sum(item["chars"] for item in context_log),
        "elapsed": time.perf_counter() - t0,
        "consistency_risk": "medium-high (stale writes possible on shared board)",
        "traceability": "high (single board audit)",
    }


# ---------------------------------------------------------------- Protocol B: event-driven
class EventEnvelope(BaseModel):
    event_id: str
    event_type: Literal["research_ready", "plan_ready", "draft_ready"]
    producer: str
    payload: dict[str, Any]
    correlation_id: str
    ts: str


def subscribers_of(event_type: str, subscriptions: dict[str, list[str]]) -> list[str]:
    """Routing is an exact string match on the event type. There is no error for a type nobody listens to."""
    return [agent for agent, wanted in subscriptions.items() if event_type in wanted]


def run_event_driven(brief: WorkBrief, LLM, subscriptions: dict[str, list[str]],
                     on_step: Callable[[str, int], None] | None = None) -> dict[str, Any]:
    """
    Agents publish compact events. Subscribers react only to events they care about.

    The researcher starts from the brief. The planner runs once `research_ready` reaches it.
    The writer runs once every event type it subscribes to has reached it.
    An agent that never receives its events never runs, and nothing raises.
    """
    researcher = LLM.with_structured_output(ResearchOutput)
    planner = LLM.with_structured_output(PlanOutput)
    writer = LLM.with_structured_output(WriterOutput)

    correlation_id = new_id("corr")
    event_log: list[EventEnvelope] = []
    context_log: list[dict[str, Any]] = []
    deliveries: list[dict[str, Any]] = []
    inbox: dict[str, dict[str, EventEnvelope]] = {agent: {} for agent in AGENTS}
    t0 = time.perf_counter()

    def publish(event_type: str, producer: str, payload: dict[str, Any]) -> EventEnvelope:
        ev = EventEnvelope(
            event_id=new_id("evt"),
            event_type=event_type,
            producer=producer,
            payload=payload,
            correlation_id=correlation_id,
            ts=now_ts(),
        )
        event_log.append(ev)
        receivers = [a for a in subscribers_of(event_type, subscriptions) if a in inbox]
        for agent in receivers:
            inbox[agent][event_type] = ev
        deliveries.append({"event_type": event_type, "producer": producer, "delivered_to": receivers})
        return ev

    def step(agent: str, context: dict[str, Any]) -> None:
        context_log.append({"agent": agent, "chars": payload_chars(context)})
        if on_step:
            on_step(agent, context_log[-1]["chars"])

    researcher_context = {"brief": brief.model_dump()}
    r = researcher.invoke(
        f"You are the researcher. Return structured output only.\n\nContext:\n{jdump(researcher_context)}"
    )
    publish("research_ready", "researcher", r.model_dump())
    step("researcher", researcher_context)

    if "research_ready" in inbox["planner"]:
        planner_context = {
            "brief": brief.model_dump(),
            "event": inbox["planner"]["research_ready"].model_dump(),
        }
        p = planner.invoke(
            f"You are the planner. Consume the research_ready event and return structured output only.\n\nContext:\n{jdump(planner_context)}"
        )
        publish("plan_ready", "planner", p.model_dump())
        step("planner", planner_context)

    w = None
    wanted = subscriptions.get("writer", [])
    if wanted and all(event_type in inbox["writer"] for event_type in wanted):
        writer_context = {
            "brief": brief.model_dump(),
            # default table: "research_event" and "plan_event", as in the notebook
            **{f"{event_type.removesuffix('_ready')}_event": inbox["writer"][event_type].model_dump()
               for event_type in wanted},
        }
        w = writer.invoke(
            f"You are the writer. Consume event payloads and return structured output only.\n\nContext:\n{jdump(writer_context)}"
        )
        publish("draft_ready", "writer", w.model_dump())
        step("writer", writer_context)

    return {
        "protocol": "event_driven",
        "task_type": brief.task_type,
        "event_log": event_log,
        "deliveries": deliveries,
        "subscriptions": subscriptions,
        "final": w,
        "context_log": context_log,
        "total_context_chars": sum(item["chars"] for item in context_log),
        "elapsed": time.perf_counter() - t0,
        "consistency_risk": "medium (routing errors more likely than stale overwrite)",
        "traceability": "medium-high (good if event IDs and correlation IDs are enforced)",
    }


# ---------------------------------------------------------------- the subscription table (edited in the lab)
def check_subscriptions(value: Any) -> tuple[dict[str, list[str]] | None, str | None]:
    """
    Check the shape only: agent name -> list of event type strings.
    Event type names are NOT checked, on purpose: a real bus accepts any string.
    """
    if not isinstance(value, dict):
        return None, "Expected a dict such as `{\"planner\": [\"research_ready\"]}`."
    out: dict[str, list[str]] = {}
    for agent, wanted in value.items():
        if agent not in AGENTS:
            return None, f"`{agent}` is not an agent in this team. The agents are: {', '.join(AGENTS)}."
        if isinstance(wanted, str):
            return None, f"The value for `{agent}` must be a list, for example `[\"{wanted}\"]`."
        if not isinstance(wanted, (list, tuple)) or not all(isinstance(t, str) for t in wanted):
            return None, f"The value for `{agent}` must be a list of event type strings."
        out[agent] = [t for t in wanted][:6]
    return out, None


def diagnose(result: dict[str, Any]) -> list[str]:
    """What a person debugging the event run would have to find out by hand."""
    notes = []
    for agent, wanted in result["subscriptions"].items():
        for event_type in wanted:
            if event_type not in EVENT_TYPES:
                notes.append(f"`{agent}` listens to `{event_type}`. No agent publishes an event of that type.")
    for d in result["deliveries"]:
        if not d["delivered_to"] and d["event_type"] != "draft_ready":
            notes.append(f"`{d['event_type']}` from `{d['producer']}` was published and reached nobody.")
    ran = {item["agent"] for item in result["context_log"]}
    for agent in AGENTS:
        if agent not in ran:
            notes.append(f"`{agent}` never ran. It is still waiting for its events.")
    return notes


# ---------------------------------------------------------------- force failure modes (no model calls)
def inject_shared_memory_failure(shared: dict[str, Any]) -> dict[str, Any]:
    board = shared["board"].model_copy(deep=True)
    noise = {
        "history": ["old update"] * 120,
        "debug": ["irrelevant detail"] * 120,
    }
    bloated = {
        "brief": board.brief.model_dump(),
        "board": board.model_dump(),
        "noise": noise,
    }
    stale_write_note = "Simulated stale overwrite: writer_b used revision N while board was already N+1"
    return {
        "bloated_payload_chars": payload_chars(bloated),
        "stale_write_note": stale_write_note,
    }


def simulate_stale_write(shared: dict[str, Any]) -> dict[str, Any]:
    """
    The stale write from the note above, played out on a copy of the board:
    writer_b reads the board at revision N, the planner updates it to N+1,
    then writer_b writes a draft that is still based on N. The board accepts it.
    """
    board = shared["board"].model_copy(deep=True)
    n = board.revision
    based_on = {e.entry_id: i + 1 for i, e in enumerate(board.entries)}   # revision each entry produced

    writer_b_read_revision = n                                            # writer_b takes its snapshot here
    board.entries.append(BlackboardEntry(
        entry_id=new_id("bb"), author="planner", kind="note",
        content={"update": "Step 2 is dropped. Budget was cut."}, ts=now_ts()))
    board.revision += 1                                                   # the board is now at N+1
    based_on[board.entries[-1].entry_id] = board.revision

    board.entries.append(BlackboardEntry(                                 # no revision check: the write goes through
        entry_id=new_id("bb"), author="writer_b", kind="draft",
        content={"final_text": "(draft that still includes step 2)", "read_at_revision": writer_b_read_revision},
        ts=now_ts()))
    board.revision += 1

    rows = [{"revision": based_on.get(e.entry_id, board.revision), "author": e.author, "kind": e.kind,
             "written from": f"revision {writer_b_read_revision} (stale)" if e.author == "writer_b"
             else "the latest board"} for e in board.entries]
    return {
        "n": n,
        "rows": rows,
        "accepted": True,
        "with_revision_check": f"rejected: writer_b read revision {writer_b_read_revision}, the board is at {n + 1}",
    }


def inject_event_failure(evented: dict[str, Any]) -> dict[str, Any]:
    log = [ev.model_dump() for ev in evented["event_log"]]
    dropped = {**log[0], "event_type": "research_rdy"}  # typo means missed subscription
    fanout = [f"shadow_subscriber_{i}" for i in range(8)]
    amplification = len(fanout)
    return {
        "dropped_event_type": dropped["event_type"],
        "delivered_to": subscribers_of(dropped["event_type"], evented["subscriptions"]),
        "fanout_subscribers": amplification,
        "duplicate_work_risk": "high",
    }
