"""
Day 2 · Session 2: episodic + procedural memory with tools.

Adapted from DAY_2_HANDS_ON_Session_2_langgraph_episodic_procedural.ipynb. The tools, the
namespaces, `persist_memories`, `build_system_prompt`, the router and the wiring are the
notebook's. What differs: the store, the checkpointer and the compiled graph are built per
browser session (the notebook keeps them as module globals), embedding calls are counted
against the lab budget, and every system prompt the agent builds is kept in a per-session
trace so the page can show what was injected.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

from core import llm

RECURSION_LIMIT = 12      # agent -> tools -> persist_memories is 3 steps; this allows 3 tool rounds plus the answer
MAX_TURN_CHARS = 600      # cap on one user message
MAX_TOKENS = 800          # cap on one model reply

USER = "ai-agent-bootcamp-42"
THREAD = "session-tools-1"
NEW_THREAD = "session-tools-2"
OTHER_USER = "someone-else-7"

TURN_MULTIPLY = "What is 21 times 7? Use the multiply_ints tool."
TURN_SNAKE = "Convert 'Hello World' to snake_case using the tool."
TURN_ROUTINE = ('Call record_routine with name="release_checklist" and '
                'steps="1) Run tests 2) Bump version 3) Tag git 4) Publish notes"')
TURN_RECALL = ("Summarize my release_checklist routine. "
               "And what did 21 times 7 give when you computed it for me earlier?")
TURN_FREE = "Which routines have you saved for me, and which tool results do you remember?"

# The wiring exactly as in the notebook.
WIRING = '''\
workflow = StateGraph(MessagesState, context_schema=AppContext)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_node("persist_memories", persist_memories)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
workflow.add_edge("tools", "persist_memories")
workflow.add_edge("persist_memories", "agent")

app = workflow.compile(checkpointer=CHECKPOINTER, store=STORE)
'''


# ---------------------------------------------------------------- the store
def _stub_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for t in texts:
        vec = [float((ord(c) % 17) / 17.0) for c in t[:24]]
        while len(vec) < 8:
            vec.append(0.0)
        out.append(vec[:8])
    return out


class CountedEmbeddings(Embeddings):
    """The notebook's embedder, with every request counted against this session's call budget."""

    def __init__(self, inner: Embeddings, budget: llm.Budget):
        self.inner, self.budget = inner, budget
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.budget.charge(1)
        self.calls += 1
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.budget.charge(1)
        self.calls += 1
        return self.inner.embed_query(text)


def build_store(budget: llm.Budget) -> tuple[InMemoryStore, dict[str, Any]]:
    """
    The long-term store, with a vector index so `store.search(..., query=...)` is semantic.
    Returns (store, info). If the embedding model can't be reached, falls back to the notebook's stub.
    """
    try:
        embedder = CountedEmbeddings(
            OpenAIEmbeddings(
                model=llm.EMBED_MODEL,
                api_key=llm.client().api_key,
                base_url=llm.OPENROUTER_BASE_URL,
                check_embedding_ctx_length=False,   # send plain text; no local tokenizer needed
                timeout=60,
                max_retries=2,
            ),
            budget,
        )
        dims = len(embedder.embed_query("dimension probe"))
    except llm.BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001 - the lab should still run without the embedding model
        store = InMemoryStore(index={"embed": _stub_embed, "dims": 8})
        return store, {"embedder": None, "model": "stub (no semantic search)", "dims": 8, "error": f"{type(e).__name__}: {e}"}
    store = InMemoryStore(
        index={
            "embed": embedder,
            "dims": dims,
            "fields": ["tool_name", "summary", "text", "routine_name", "steps", "$"],
        }
    )
    return store, {"embedder": embedder, "model": llm.EMBED_MODEL, "dims": dims, "error": None}


@dataclass(frozen=True)
class AppContext:
    user_id: str


def ns_episodic(ctx: AppContext) -> tuple[str, str]:
    return (ctx.user_id, "tool_episodes")


def ns_procedural(ctx: AppContext) -> tuple[str, str]:
    return (ctx.user_id, "routines")


def _iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------- tools
@tool
def multiply_ints(a: int, b: int) -> int:
    """Multiply two integers. Use for quick arithmetic."""
    return a * b


@tool
def to_snake_case(text: str) -> str:
    """Convert a short phrase to snake_case (letters and spaces only)."""
    cleaned = "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in text)
    return "_".join(cleaned.split())


@tool
def record_routine(name: str, steps: str) -> str:
    """Save a named reusable routine (numbered steps) for this user."""
    return json.dumps({"ok": True, "routine": name, "saved_steps_preview": steps[:120]})


TOOLS = [multiply_ints, to_snake_case, record_routine]


# ---------------------------------------------------------------- writing memories
def _last_ai_with_tool_calls(msgs: list[BaseMessage]) -> AIMessage | None:
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and (m.tool_calls or []):
            return m
    return None


def _tool_results_after_ai(msgs: list[BaseMessage], ai: AIMessage) -> list[ToolMessage]:
    idx = msgs.index(ai)
    out: list[ToolMessage] = []
    for j in range(idx + 1, len(msgs)):
        if isinstance(msgs[j], ToolMessage):
            out.append(msgs[j])
        else:
            break
    return out


def persist_memories(state: MessagesState, runtime: Runtime[AppContext]) -> dict:
    """Episodic: each ordinary tool call + result. Procedural: record_routine → store."""
    msgs = state["messages"]
    ai = _last_ai_with_tool_calls(msgs)
    if ai is None:
        return {}
    ctx = runtime.context
    tool_results = _tool_results_after_ai(msgs, ai)
    if not tool_results:
        return {}

    calls = list(ai.tool_calls or [])
    by_id = {tm.tool_call_id: tm for tm in tool_results}

    for call in calls:
        tid = call.get("id") or call.get("tool_call_id")
        name = call.get("name")
        args = call.get("args") or {}
        tm = by_id.get(tid)
        if tm is None:
            continue

        if name == "record_routine":
            routine_name = str(args.get("name", "unnamed"))
            steps = str(args.get("steps", ""))
            runtime.store.put(
                ns_procedural(ctx),
                f"routine_{routine_name}",
                {
                    "routine_name": routine_name,
                    "steps": steps,
                    "updated_at": _iso(),
                },
            )
            continue

        summary = f"{name}({args}) -> {str(tm.content)[:500]}"
        runtime.store.put(
            ns_episodic(ctx),
            str(uuid.uuid4()),
            {
                "tool_name": name,
                "args": args,
                "result_preview": str(tm.content)[:1500],
                "summary": summary,
                "created_at": _iso(),
            },
        )

    return {}


# ---------------------------------------------------------------- reading memories
def build_system_prompt(runtime: Runtime[AppContext], user_query: str) -> str:
    ctx = runtime.context
    epi = list(
        runtime.store.search(
            ns_episodic(ctx),
            query=user_query or "recent tool usage",
            limit=4,
        )
    )
    proc_items = list(runtime.store.search(ns_procedural(ctx), limit=20))

    epi_lines = [f"- {it.value.get('summary', it.value)}" for it in epi]
    episodic_block = "\n".join(epi_lines) if epi_lines else "(no tool episodes yet)"

    proc_lines = []
    for it in proc_items:
        v = it.value
        proc_lines.append(f"**{v.get('routine_name', it.key)}**:\n{v.get('steps', v)}")
    proc_block = "\n\n".join(proc_lines) if proc_lines else "(no saved routines yet)"

    return (
        "You are a helpful assistant with tools. Use tools when they help. "
        "When the user wants a repeatable workflow remembered, call record_routine.\n\n"
        f"Relevant past tool episodes:\n{episodic_block}\n\n"
        f"Saved procedural routines:\n{proc_block}"
    )


def route_after_agent(state: MessagesState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


# ---------------------------------------------------------------- the graph
def build_app(chat_model, store: InMemoryStore, checkpointer: InMemorySaver, trace: list[dict[str, Any]]):
    """
    Compile the notebook's graph: agent -> tools -> persist_memories -> agent.

    `trace` is this session's list; the agent node appends every system prompt it builds,
    so the page can show what was retrieved and injected.
    """
    bound = chat_model.bind_tools(TOOLS)

    def agent_node(state: MessagesState, runtime: Runtime[AppContext]) -> dict:
        h = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        uq = (h.content if h and isinstance(h.content, str) else "") or ""

        sys = SystemMessage(content=build_system_prompt(runtime, uq))
        trace.append({"user_id": runtime.context.user_id, "query": uq, "system_prompt": sys.content})
        reply = bound.invoke([sys, *state["messages"]])
        return {"messages": [reply]}

    tool_node = ToolNode(TOOLS)

    workflow = StateGraph(MessagesState, context_schema=AppContext)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("persist_memories", persist_memories)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    workflow.add_edge("tools", "persist_memories")
    workflow.add_edge("persist_memories", "agent")

    return workflow.compile(checkpointer=checkpointer, store=store)


# ---------------------------------------------------------------- inspecting the store
def store_rows(store: InMemoryStore, user_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Episodic rows and routines of one user, oldest first. No query, so no embedding call."""
    ctx = AppContext(user_id=user_id)
    episodes = [{"key": it.key, **it.value} for it in store.search(ns_episodic(ctx), limit=100)]
    routines = [{"key": it.key, **it.value} for it in store.search(ns_procedural(ctx), limit=100)]
    episodes.sort(key=lambda r: str(r.get("created_at", "")))
    routines.sort(key=lambda r: str(r.get("updated_at", "")))
    return episodes, routines


def namespace_counts(store: InMemoryStore) -> list[dict[str, Any]]:
    """Every namespace in the store with its number of rows."""
    return [{"namespace": str(tuple(ns)), "rows": len(store.search(tuple(ns), limit=1000))}
            for ns in sorted(store.list_namespaces())]


def thread_messages(app, thread_id: str) -> list[BaseMessage]:
    """What the checkpointer holds for one thread (thread memory)."""
    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
    return list((snapshot.values or {}).get("messages", []))


def _marks(rows: list[dict[str, Any]]) -> set[str]:
    return {json.dumps(r, sort_keys=True, default=str) for r in rows}


# ---------------------------------------------------------------- one turn
def run_turn(app, store: InMemoryStore, trace: list[dict[str, Any]], thread_id: str, user_id: str, text: str,
             on_step=None) -> dict[str, Any]:
    """
    One user turn, as in the notebook's `run_turn`, streamed node by node.

    Returns what the page shows: the new messages, the system prompts built during the turn,
    and the rows `persist_memories` wrote (found by comparing the store before and after).
    """
    text = text.strip()[:MAX_TURN_CHARS]
    cfg: RunnableConfig = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    before_messages = len(thread_messages(app, thread_id))
    epi_before, proc_before = store_rows(store, user_id)
    trace_start = len(trace)

    human = HumanMessage(content=text, id=str(uuid.uuid4()))
    steps: list[tuple[str, list[BaseMessage]]] = []
    error = None
    try:
        for update in app.stream({"messages": [human]}, cfg, context=AppContext(user_id=user_id),
                                 stream_mode="updates"):
            for node, payload in update.items():
                steps.append((node, list((payload or {}).get("messages", []))))
                if on_step:
                    on_step(len(steps), node)
    except GraphRecursionError as e:
        error = str(e).split("\n")[0]

    messages = thread_messages(app, thread_id)
    epi_after, proc_after = store_rows(store, user_id)
    seen_epi, seen_proc = _marks(epi_before), _marks(proc_before)
    last = messages[-1] if messages else None
    final = ""
    if isinstance(last, AIMessage) and not last.tool_calls and error is None:
        final = last.content if isinstance(last.content, str) else str(last.content)
    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "text": text,
        "steps": steps,
        "new_messages": [human, *[m for _node, msgs in steps for m in msgs]],
        "final": final,
        "error": error,
        "messages_before": before_messages,
        "messages_after": len(messages),
        "prompts": [t["system_prompt"] for t in trace[trace_start:]],
        "wrote_episodes": [r for r in epi_after if json.dumps(r, sort_keys=True, default=str) not in seen_epi],
        "wrote_routines": [r for r in proc_after if json.dumps(r, sort_keys=True, default=str) not in seen_proc],
        "episodes_total": len(epi_after),
        "routines_total": len(proc_after),
    }
