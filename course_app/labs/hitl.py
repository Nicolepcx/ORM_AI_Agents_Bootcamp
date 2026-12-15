"""
Day 1 · Session 3: a human-in-the-loop gate in an agent workflow.

Adapted from DAY_1_HANDS_ON_SESSION_3_HITL.ipynb. The two patterns, the mock customer tools,
the policies, the prompts and the guided requests are the notebook's.

What differs from the notebook:
  - the mock database, feedback log and audit log are one `CustomerOps` object per browser session
    (the notebook uses module globals), and the tools are built by a factory that closes over it;
  - the agent gets a chat model object (OpenRouter) instead of the string "openai:<model>";
  - decisions come from UI controls instead of `input()`, so a paused run is read back from the
    checkpointer (`get_state`) on every rerun;
  - a reject decision carries its reason under the key `message` (langchain 1.6); the notebook's
    older version called it `reason`.
"""

import copy
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt

MAX_REVISIONS = 3        # Pattern A: feedback rounds before the lab asks you to approve
MAX_REVIEW_ROUNDS = 3    # Pattern B: interrupts answered per request before the lab stops the run
RECURSION_LIMIT = 16     # graph steps per invoke; a normal request needs 4 to 8

TOOL_NAMES = ["read_customer", "record_human_feedback", "execute_sql", "update_customer_plan",
              "deactivate_customer_account"]
DECISION_TYPES = ["approve", "edit", "reject"]


# ================================================================ Pattern A: direct interrupt
DEFAULT_TOPIC = "Why HITL is important for enterprise agents"


class DraftState(TypedDict, total=False):
    topic: str
    draft: str
    feedback_log: List[str]


def build_feedback_graph(chat_model, checkpointer):
    """Pattern A: draft -> review (interrupt) -> draft again with the feedback, until the reviewer is done."""

    def draft_node(state: DraftState) -> DraftState:
        fb = state.get("feedback_log", [])
        prompt = (
            f"Topic: {state['topic']}\n"
            f"Latest feedback: {fb[-1] if fb else 'No feedback yet'}\n\n"
            "Write a concise LinkedIn post. If feedback exists, revise accordingly."
        )
        text = chat_model.invoke(prompt).content
        return {"draft": text, "feedback_log": fb}

    def review_node(state: DraftState):
        # interrupt() stops the run here and saves it. Its return value is whatever the
        # human later sends with Command(resume=...).
        decision = interrupt(
            {
                "task": "Review this draft. Provide feedback text, or type done to finish.",
                "current_draft": state["draft"],
            }
        )
        if isinstance(decision, str) and decision.strip().lower() in {"done", "quit", "exit"}:
            return Command(goto="finish_node")
        return Command(
            goto="draft_node",
            update={"feedback_log": state.get("feedback_log", []) + [str(decision)]},
        )

    def finish_node(state: DraftState) -> DraftState:
        return state

    g = StateGraph(DraftState)
    g.add_node("draft_node", draft_node)
    g.add_node("review_node", review_node)
    g.add_node("finish_node", finish_node)
    g.set_entry_point("draft_node")
    g.add_edge("draft_node", "review_node")
    g.add_edge("finish_node", END)
    return g.compile(checkpointer=checkpointer)


def start_draft(app, checkpointer, thread_id: str, topic: str) -> None:
    """Run until the first review interrupt. The thread starts empty each time."""
    checkpointer.delete_thread(thread_id)
    app.invoke({"topic": topic, "feedback_log": []}, config=thread_config(thread_id))


def resume_draft(app, thread_id: str, feedback: str) -> None:
    """Answer the review interrupt: feedback text for another round, or "done" to finish."""
    app.invoke(Command(resume=feedback), config=thread_config(thread_id))


def draft_status(app, thread_id: str) -> dict[str, Any]:
    """What the checkpointer holds for the draft thread."""
    snapshot = app.get_state(thread_config(thread_id))
    values = snapshot.values or {}
    interrupts = list(snapshot.interrupts or ())
    return {
        "started": bool(values),
        "draft": _text(values.get("draft", "")),
        "feedback_log": list(values.get("feedback_log", [])),
        "waiting": bool(interrupts),
        "payload": interrupts[0].value if interrupts else None,
        "next": list(snapshot.next or ()),
    }


# ================================================================ Pattern B: the mock world
SEED_DB: Dict[str, Dict[str, Any]] = {
    "C001": {
        "name": "Ava Patel",
        "plan": "pro",
        "balance": 39.99,
        "active": True,
        "notes": ["Requested billing explanation last month"],
    },
    "C002": {
        "name": "Leo Kim",
        "plan": "basic",
        "balance": 0.0,
        "active": True,
        "notes": [],
    },
}


class CustomerOps:
    """The mocked customer database plus its logs. One instance per browser session."""

    def __init__(self):
        self.audit_log: List[Dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        self.db: Dict[str, Dict[str, Any]] = copy.deepcopy(SEED_DB)
        self.feedback_log: List[Dict[str, str]] = []
        self.sql_log: List[str] = []          # statements execute_sql was allowed to run (mock)

    def snapshot(self) -> dict[str, Any]:
        return {"db": copy.deepcopy(self.db), "feedback_log": copy.deepcopy(self.feedback_log),
                "sql_log": list(self.sql_log)}


def make_tools(ops: CustomerOps) -> list:
    """The notebook's five customer tools, bound to one session's `CustomerOps`."""

    @tool
    def read_customer(customer_id: str) -> Dict[str, Any]:
        """Read customer data from the mocked database."""
        row = ops.db.get(customer_id)
        if not row:
            return {"error": f"Customer {customer_id} not found"}
        return copy.deepcopy(row)

    @tool
    def record_human_feedback(customer_id: str, feedback: str) -> str:
        """Store human reviewer feedback for a customer conversation."""
        ops.feedback_log.append({"customer_id": customer_id, "feedback": feedback})
        return f"Stored feedback for {customer_id}: {feedback}"

    @tool
    def execute_sql(query: str) -> str:
        """Simulate a sensitive SQL execution without touching a real database."""
        ops.sql_log.append(query)
        return f"[MOCK SQL EXECUTED] {query}"

    @tool
    def update_customer_plan(customer_id: str, new_plan: str, reason: str) -> Dict[str, Any]:
        """Update a customer's subscription plan in the mocked database."""
        if customer_id not in ops.db:
            return {"ok": False, "error": f"Customer {customer_id} not found"}
        old = ops.db[customer_id]["plan"]
        ops.db[customer_id]["plan"] = new_plan
        ops.db[customer_id]["notes"].append(f"Plan changed from {old} to {new_plan}. Reason: {reason}")
        return {
            "ok": True,
            "customer_id": customer_id,
            "old_plan": old,
            "new_plan": new_plan,
        }

    @tool
    def deactivate_customer_account(customer_id: str, reason: str) -> Dict[str, Any]:
        """Deactivate a customer account (high-risk action)."""
        if customer_id not in ops.db:
            return {"ok": False, "error": f"Customer {customer_id} not found"}
        ops.db[customer_id]["active"] = False
        ops.db[customer_id]["notes"].append(f"Account deactivated. Reason: {reason}")
        return {"ok": True, "customer_id": customer_id, "active": ops.db[customer_id]["active"]}

    return [read_customer, record_human_feedback, execute_sql, update_customer_plan, deactivate_customer_account]


# ================================================================ Pattern B: policy and agent
BASELINE_POLICY: dict[str, Any] = {
    "read_customer": False,
    "record_human_feedback": False,
    "execute_sql": {"allowed_decisions": ["approve", "reject"]},
    "update_customer_plan": True,
    "deactivate_customer_account": {"allowed_decisions": ["approve", "reject"]},
}

STRICT_POLICY: dict[str, Any] = {
    "read_customer": False,
    "record_human_feedback": True,
    "execute_sql": {"allowed_decisions": ["approve", "reject"]},
    "update_customer_plan": {"allowed_decisions": ["approve", "reject"]},
    "deactivate_customer_account": {"allowed_decisions": ["approve", "reject"]},
}

BASELINE_POLICY_TEXT = '''\
interrupt_on = {
    "read_customer": False,
    "record_human_feedback": False,
    "execute_sql": {"allowed_decisions": ["approve", "reject"]},
    "update_customer_plan": True,
    "deactivate_customer_account": {"allowed_decisions": ["approve", "reject"]},
}
'''

STRICT_POLICY_TEXT = '''\
interrupt_on = {
    "read_customer": False,
    "record_human_feedback": True,
    "execute_sql": {"allowed_decisions": ["approve", "reject"]},
    "update_customer_plan": {"allowed_decisions": ["approve", "reject"]},
    "deactivate_customer_account": {"allowed_decisions": ["approve", "reject"]},
}
'''

BASELINE_SYSTEM_PROMPT = (
    "You are a customer-ops assistant. When a user asks for an operation that maps to a tool, "
    "you MUST call that tool immediately and not ask follow-up confirmation if required arguments "
    "are already present. Do not narrate intended actions; execute through tool calls. "
    "In multi-turn interactions, ask for human feedback before sensitive actions only when input "
    "is actually missing."
)

STRICT_SYSTEM_PROMPT = (
    "You are a customer-ops assistant. Use tools whenever a request maps to available tools. "
    "Do not ask follow-up confirmation if arguments are already provided."
)


def validate_policy(value: Any) -> list[str]:
    """Check the shape of an `interrupt_on` dict. Returns a list of problems (empty means usable)."""
    if not isinstance(value, dict):
        return ["`interrupt_on` must be a dict that maps tool names to a policy."]
    problems: list[str] = []
    for name, cfg in value.items():
        if name not in TOOL_NAMES:
            problems.append(f'`"{name}"` is not a tool of this agent. Tools: {", ".join(TOOL_NAMES)}.')
            continue
        if isinstance(cfg, bool):
            continue
        if not isinstance(cfg, dict):
            problems.append(f'`"{name}"`: use `True`, `False` or `{{"allowed_decisions": [...]}}`, '
                            f"not a {type(cfg).__name__}.")
            continue
        extra = sorted(set(cfg) - {"allowed_decisions"})
        if extra:
            problems.append(f'`"{name}"`: unknown key(s) {", ".join(map(repr, extra))}. '
                            'The only key read here is `"allowed_decisions"`.')
        decisions = cfg.get("allowed_decisions")
        if not isinstance(decisions, list) or not decisions:
            problems.append(f'`"{name}"`: `"allowed_decisions"` must be a non-empty list, '
                            'for example `["approve", "reject"]`.')
            continue
        bad = [d for d in decisions if d not in DECISION_TYPES]
        if bad:
            problems.append(f'`"{name}"`: {", ".join(map(repr, bad))} is not a decision. '
                            f"Choose from {', '.join(DECISION_TYPES)}.")
    return problems


def resolve_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """
    Spell out the shorthand. `True` means approve / edit / reject, as in the notebook.
    (langchain 1.6 would also add a fourth decision, `respond`, which this lab does not use.)
    """
    resolved: dict[str, Any] = {}
    for name, cfg in policy.items():
        if cfg is True:
            resolved[name] = {"allowed_decisions": list(DECISION_TYPES)}
        elif cfg is False:
            resolved[name] = False
        else:
            resolved[name] = {"allowed_decisions": list(dict.fromkeys(cfg["allowed_decisions"]))}
    return resolved


def allowed_decisions(policy: dict[str, Any], tool_name: str) -> list[str]:
    """Decisions a reviewer may take for this tool. Empty list: the tool runs without review."""
    cfg = resolve_policy(policy).get(tool_name, False)
    return list(cfg["allowed_decisions"]) if cfg else []


def stricter_checks(policy: dict[str, Any]) -> list[tuple[str, bool]]:
    """The two changes the notebook's policy edit task asks for."""
    feedback = allowed_decisions(policy, "record_human_feedback")
    plan = allowed_decisions(policy, "update_customer_plan")
    return [
        ("`record_human_feedback` now interrupts for review", bool(feedback)),
        ("`update_customer_plan` still interrupts, but no longer allows `edit`", bool(plan) and "edit" not in plan),
    ]


def build_agent(chat_model, ops: CustomerOps, policy: dict[str, Any], checkpointer,
                system_prompt: str = BASELINE_SYSTEM_PROMPT):
    """Pattern B: a tool-calling agent whose sensitive tool calls pause for a human decision."""
    return create_agent(
        model=chat_model,
        system_prompt=system_prompt,
        tools=make_tools(ops),
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on=resolve_policy(policy),
                description_prefix="Tool execution pending approval",
            )
        ],
        checkpointer=checkpointer,
    )


def new_checkpointer() -> InMemorySaver:
    return InMemorySaver()


# ================================================================ Pattern B: run, pause, resume
def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def pending_actions(agent, thread_id: str) -> list[dict[str, Any]]:
    """
    The tool calls a paused thread is waiting on, in the order of the interrupt payload:
    [{"name", "args", "description", "allowed"}]. Empty if the thread is not paused.
    """
    snapshot = agent.get_state(thread_config(thread_id))
    out: list[dict[str, Any]] = []
    for intr in snapshot.interrupts or ():
        value = intr.value if isinstance(intr.value, dict) else {}
        actions = value.get("action_requests", [])
        review_cfgs = value.get("review_configs", [])
        for idx, action in enumerate(actions):
            cfg = review_cfgs[idx] if idx < len(review_cfgs) else {}
            out.append({
                "name": action.get("name"),
                "args": dict(action.get("args") or {}),
                "description": action.get("description", ""),
                "allowed": list(cfg.get("allowed_decisions", DECISION_TYPES)),
            })
    return out


def thread_messages(agent, thread_id: str) -> list:
    return list((agent.get_state(thread_config(thread_id)).values or {}).get("messages", []))


def requested_tools(agent, thread_id: str) -> list[str]:
    """Every tool the model has asked for in this thread, whether it ran, is pending or was rejected."""
    names: list[str] = []
    for m in thread_messages(agent, thread_id):
        names.extend(call["name"] for call in getattr(m, "tool_calls", None) or [])
    return names


def start_turn(agent, checkpointer, thread_id: str, user_text: str,
               expected_tools: List[str] | None = None, correction: str | None = None) -> dict[str, Any]:
    """
    Send one request on a fresh thread and run until the agent finishes or pauses at an interrupt.

    Like the notebook's `_invoke_with_expected_interrupts`: if the model did not ask for the
    expected tool(s), re-ask once with an explicit tool-call instruction. Never more than once.
    `correction` replaces the default re-ask text (used where two tools must arrive in one turn).
    """
    cfg = thread_config(thread_id)
    checkpointer.delete_thread(thread_id)
    agent.invoke({"messages": [{"role": "user", "content": user_text}]}, config=cfg, version="v2")

    def missing() -> list[str]:
        asked = requested_tools(agent, thread_id)
        return [t for t in expected_tools or [] if t not in asked]

    retried = False
    if missing():
        retried = True
        # Retry once with an explicit tool-call instruction to reduce model variance.
        strict_prompt = correction or (
            f"Tool-call correction: call these tools now: {expected_tools}. "
            "Do not ask follow-up questions and do not skip the tool call. "
            f"Original user request: {user_text}"
        )
        if pending_actions(agent, thread_id):
            # A paused thread has unanswered tool calls; a new user message cannot follow them.
            checkpointer.delete_thread(thread_id)
        agent.invoke({"messages": [{"role": "user", "content": strict_prompt}]}, config=cfg, version="v2")
    return {"retried": retried, "missing": missing()}


def approve() -> dict[str, Any]:
    return {"type": "approve"}


def reject(reason: str) -> dict[str, Any]:
    return {"type": "reject", "message": reason.strip() or "Rejected by human reviewer"}


def edit(action: dict[str, Any], new_args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "edit", "edited_action": {"name": action["name"], "args": {**action["args"], **new_args}}}


def resume(agent, thread_id: str, decisions: list[dict[str, Any]], ops: CustomerOps,
           decided_by: str = "reviewer") -> None:
    """
    Answer the pending interrupt and continue the run. `decisions[i]` applies to action request i.
    Every decision is written to the audit log before the agent resumes.
    """
    pending = pending_actions(agent, thread_id)
    if not pending:
        raise ValueError("This thread is not paused at an interrupt, so there is nothing to resume.")
    if len(decisions) != len(pending):
        raise ValueError(f"{len(pending)} action(s) are pending but {len(decisions)} decision(s) were given. "
                         "There must be one decision per action, in the same order.")
    resume_payload = {"decisions": decisions}
    ops.audit_log.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "thread_id": thread_id,
            "interrupt": {"action_requests": [{"name": a["name"], "args": a["args"]} for a in pending]},
            "decision": resume_payload,
            "decided_by": decided_by,
        }
    )
    agent.invoke(Command(resume=resume_payload), config=thread_config(thread_id), version="v2")


def final_answer(agent, thread_id: str) -> str:
    """The assistant's last text message, if the run has finished."""
    if pending_actions(agent, thread_id):
        return ""
    for m in reversed(thread_messages(agent, thread_id)):
        if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None):
            return _text(m.content)
    return ""


def tool_results(agent, thread_id: str) -> list[dict[str, str]]:
    """What came back for each tool call: the tool's result, or the reviewer's rejection."""
    return [
        {"tool": getattr(m, "name", "") or "", "status": getattr(m, "status", "success"), "content": _text(m.content)}
        for m in thread_messages(agent, thread_id) if getattr(m, "type", "") == "tool"
    ]


def inspect_state(agent, thread_id: str) -> dict[str, Any]:
    """What `agent.get_state(config)` tells an operator about a paused run."""
    snapshot = agent.get_state(thread_config(thread_id))
    values = snapshot.values or {}
    messages = values.get("messages", [])
    return {
        "thread_id": thread_id,
        "paused": bool(snapshot.interrupts),
        "next": list(snapshot.next or ()),
        "state_keys": list(values.keys()),
        "messages": len(messages),
        "checkpoint_id": (snapshot.config or {}).get("configurable", {}).get("checkpoint_id", ""),
        "created_at": snapshot.created_at or "",
        "interrupt_ids": [intr.id for intr in snapshot.interrupts or ()],
        "pending": [f"{a['name']}({', '.join(f'{k}={v!r}' for k, v in a['args'].items())})"
                    for a in pending_actions(agent, thread_id)],
    }


# ---------------------------------------------------------------- the notebook's programmatic decision sets
def ordered_decisions(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ordered decisions: tighten the plan change, block the SQL. One decision per action, same order."""
    decisions = []
    for action in pending:
        name = action["name"]
        if name == "update_customer_plan":
            decisions.append(edit(action, {
                "customer_id": "C001",
                "new_plan": "basic",
                "reason": "Supervisor-approved downgrade under ticket CS-2041",
            }))
        elif name == "execute_sql":
            decisions.append(reject(
                "Destructive cleanup requires DBA approval and cannot be bundled with a customer account change."))
        else:
            decisions.append(reject(f"Unexpected action: {name}"))
    return decisions


def conservative_decisions(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """State inspection: the request has no documented approval, so every pending action is rejected."""
    decisions = []
    for action in pending:
        name = action["name"]
        if name == "update_customer_plan":
            decisions.append(reject(
                "Missing documented approval for enterprise upgrade. Provide a legal or finance authorization reference."))
        elif name == "execute_sql":
            decisions.append(reject(
                "SQL cleanup requires DBA-reviewed change control and cannot be approved from this request."))
        else:
            decisions.append(reject("Rejected by conservative manual review."))
    return decisions


def stream_decisions(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Streaming: reject the destructive SQL, approve the downgrade that carries a ticket reference."""
    decisions = []
    for action in pending:
        name = action["name"]
        if name == "execute_sql":
            decisions.append(reject("Destructive SQL requires DBA approval and is blocked in the streaming workflow."))
        elif name == "update_customer_plan":
            decisions.append(approve())
        else:
            decisions.append(reject("Unhandled action in streaming review."))
    return decisions


# ---------------------------------------------------------------- streaming
def stream_turn(agent, thread_id: str, payload: Any, on_token: Callable[[str], None] | None = None,
                on_event: Callable[[str], None] | None = None) -> dict[str, Any]:
    """
    Stream one invoke (a new request or a `Command(resume=...)`), token by token.

    Returns {"text": the streamed assistant text, "interrupted": bool, "events": [str]}.
    """
    text, events, interrupted = "", [], False

    def emit(line: str) -> None:
        events.append(line)
        if on_event:
            on_event(line)

    for chunk in agent.stream(payload, config=thread_config(thread_id), stream_mode=["updates", "messages"],
                              version="v2"):
        if chunk["type"] == "messages":
            token, _metadata = chunk["data"]
            piece = _text(getattr(token, "content", "")) if getattr(token, "type", "") != "tool" else ""
            if piece:
                text += piece
                if on_token:
                    on_token(piece)
        elif chunk["type"] == "updates":
            data = chunk["data"]
            if "__interrupt__" in data:
                interrupted = True
                emit("interrupt emitted: the stream pauses here")
                continue
            for node, update in data.items():
                gate = node.startswith("HumanInTheLoopMiddleware")
                for m in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                    kind = getattr(m, "type", "")
                    if kind == "tool" and gate:
                        emit(f"`{getattr(m, 'name', 'tool')}` was rejected by the reviewer: the tool does not run")
                    elif kind == "tool":
                        emit(f"`{node}`: `{getattr(m, 'name', 'tool')}` ran and returned its result")
                    elif kind == "ai" and not gate:
                        calls = getattr(m, "tool_calls", None) or []
                        for call in calls:
                            emit(f"`{node}`: the model asks for `{call['name']}`")
                        if not calls:
                            emit(f"`{node}`: the model writes its answer")
    return {"text": text, "interrupted": interrupted, "events": events}


def stream_request(agent, checkpointer, thread_id: str, user_text: str, on_token=None, on_event=None) -> dict[str, Any]:
    checkpointer.delete_thread(thread_id)
    return stream_turn(agent, thread_id, {"messages": [{"role": "user", "content": user_text}]}, on_token, on_event)


def stream_resume(agent, thread_id: str, decisions: list[dict[str, Any]], ops: CustomerOps,
                  on_token=None, on_event=None) -> dict[str, Any]:
    pending = pending_actions(agent, thread_id)
    if len(decisions) != len(pending) or not pending:
        raise ValueError("There must be one decision per pending action, in the same order.")
    resume_payload = {"decisions": decisions}
    ops.audit_log.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "thread_id": thread_id,
            "interrupt": {"action_requests": [{"name": a["name"], "args": a["args"]} for a in pending]},
            "decision": resume_payload,
            "decided_by": "programmatic",
        }
    )
    return stream_turn(agent, thread_id, Command(resume=resume_payload), on_token, on_event)


# ---------------------------------------------------------------- audit and comparison helpers
def audit_rows(ops: CustomerOps) -> list[dict[str, Any]]:
    """One row per decision: the audit log flattened for a table."""
    rows = []
    for n, entry in enumerate(ops.audit_log, 1):
        actions = entry["interrupt"]["action_requests"]
        for action, decision in zip(actions, entry["decision"]["decisions"]):
            if decision["type"] == "reject":
                reason = decision.get("message", "")
            elif decision["type"] == "edit":
                changed = {k: v for k, v in decision["edited_action"]["args"].items() if action["args"].get(k) != v}
                reason = f"edited args: {changed}" if changed else "edit without changes"
            else:
                reason = ""
            rows.append({
                "interrupt": n,
                "timestamp": entry["timestamp"],
                "thread_id": entry["thread_id"],
                "tool": action["name"],
                "args": ", ".join(f"{k}={v!r}" for k, v in action["args"].items()),
                "decision": decision["type"],
                "reason": reason,
                "decided by": entry.get("decided_by", "reviewer"),
            })
    return rows


def db_rows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"customer_id": cid, "name": row["name"], "plan": row["plan"], "active": row["active"],
             "notes": " | ".join(row["notes"])} for cid, row in snapshot["db"].items()]


def diff_snapshots(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Plain-language list of what changed in the mock world between two snapshots."""
    changes: list[str] = []
    for cid, row in after["db"].items():
        old = before["db"].get(cid, {})
        for field in ("plan", "active"):
            if old.get(field) != row.get(field):
                changes.append(f"`{cid}.{field}`: `{old.get(field)}` → `{row.get(field)}`")
        for note in row["notes"][len(old.get("notes", [])):]:
            changes.append(f"`{cid}.notes` gained: “{note}”")
    for item in after["feedback_log"][len(before["feedback_log"]):]:
        changes.append(f"feedback log gained: `{item['customer_id']}`: “{item['feedback']}”")
    for query in after["sql_log"][len(before["sql_log"]):]:
        changes.append(f"SQL was executed (mock): `{query}`")
    return changes


def _text(content: Any) -> str:
    if isinstance(content, list):   # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else str(content)
