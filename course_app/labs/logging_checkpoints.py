"""
Day 2 · Session 4: log state transitions + inspect checkpoints.

Adapted from DAY_2_HANDS_ON_SESSION_4_langgraph_logging_checkpointing.ipynb. The graph, the
tools, the system prompt, `summarize_update`, `log_state_transition`, `run_tracked` and the
checkpoint timeline are the notebook's. What differs: the notebook logs to one process-wide
logger (stderr); many attendees share this server, so each run gets its own logger that
collects its lines in a list. The log line is a template you can edit in the lab.
"""

import json
import logging
import string
from typing import Annotated, Any, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from core import code_input

RECURSION_LIMIT = 8       # as in the notebook
MAX_PROMPT_CHARS = 600    # cap on one user message
MAX_TOKENS = 400          # cap on one model reply

PROMPT_A = (
    "Count the words in this sentence exactly using the tool: "
    "'LangGraph checkpointing helps debug agent workflows.'"
)
PROMPT_B = PROMPT_A.replace("exactly", "precisely")
# A second small perturbation to try: three words change, and the path through the graph may change with them.
PROMPT_B_NO_TOOL = PROMPT_A.replace("exactly using the tool", "yourself, without a tool")

SYSTEM = (
    "You are a concise assistant. Tools: word_stats, add_small. "
    "Use word_stats when the user asks for counts on a specific string. "
    "Use add_small for explicit small-integer arithmetic. "
    "If no tool is needed, answer directly in one short paragraph."
)

# The notebook's log line: LOG.info("[%s] step=%s thread=%s node=%s | %s", ...), written as a template.
LOG_FORMAT = "[{run}] step={step} thread={thread} node={node} | {summary}"
LOG_FORMAT_SOURCE = f'LOG_FORMAT = "{LOG_FORMAT}"\n'
LOG_FIELDS = ("run", "step", "thread", "node", "summary")
MAX_FORMAT_CHARS = 200

# The wiring exactly as in the notebook.
WIRING = '''\
checkpointer = InMemorySaver()
workflow = StateGraph(AgentState)
workflow.add_node("llm", llm_node)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "llm")
workflow.add_conditional_edges("llm", route_after_llm, {"tools": "tools", END: END})
workflow.add_edge("tools", "llm")

app = workflow.compile(checkpointer=checkpointer)
'''

SQLITE_SNIPPET = '''\
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
app = workflow.compile(checkpointer=checkpointer)
'''


# ---------------------------------------------------------------- tools and graph
@tool
def word_stats(text: str) -> dict:
    """Return character and word counts for a single line of text."""
    t = text.strip()
    return {"chars": len(t), "words": len(t.split()) if t else 0}


@tool
def add_small(a: int, b: int) -> int:
    """Add two small integers."""
    return int(a) + int(b)


TOOLS = [word_stats, add_small]


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


def route_after_llm(state: AgentState):
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    return "tools" if calls else END


def build_app(chat_model, checkpointer: InMemorySaver):
    """Compile the notebook's graph: llm -> optional tools -> llm, with a checkpointer."""
    llm = chat_model.bind_tools(TOOLS, tool_choice="auto")

    def llm_node(state: AgentState) -> AgentState:
        msgs = [SystemMessage(content=SYSTEM), *state["messages"]]
        return {"messages": [llm.invoke(msgs)]}

    tool_node = ToolNode(tools=TOOLS)

    workflow = StateGraph(AgentState)
    workflow.add_node("llm", llm_node)
    workflow.add_node("tools", tool_node)
    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges("llm", route_after_llm, {"tools": "tools", END: END})
    workflow.add_edge("tools", "llm")

    return workflow.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- the log line format
def parse_log_format(text: str) -> code_input.Parsed:
    """
    Read `LOG_FORMAT = "..."` from the editor. Nothing is executed: the string is a literal, and
    only the plain placeholders in LOG_FIELDS are accepted (no attribute or index access,
    no conversions, no format specs).
    """
    parsed = code_input.parse_literal(text, str, name="LOG_FORMAT")
    if not parsed.ok:
        return parsed
    template = parsed.value
    if not template.strip():
        return code_input.Parsed(error="The format is empty. Every log line would be blank.")
    if len(template) > MAX_FORMAT_CHARS or "\n" in template or "\r" in template:
        return code_input.Parsed(error=f"Keep the format on one line and under {MAX_FORMAT_CHARS} characters.")
    allowed = ", ".join("{" + f + "}" for f in LOG_FIELDS)
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError as e:
        return code_input.Parsed(error=f"Not a valid format string: {e}. Braces must come in pairs, like {{node}}.")
    for _literal, field, spec, conversion in fields:
        if field is None:
            continue
        if field not in LOG_FIELDS:
            return code_input.Parsed(error=f"Unknown placeholder {{{field}}}. Available: {allowed}.")
        if spec or conversion:
            return code_input.Parsed(error=f"Use the plain placeholder {{{field}}}, without `!` or `:` options.")
    return code_input.Parsed(value=template, read_as="log format")


def render_log_line(log_format: str, *, run: str, step: int, thread: str, node: str, summary: str) -> str:
    """Fill a format that `parse_log_format` accepted. Values are plain strings and ints."""
    return log_format.format_map({"run": str(run), "step": int(step), "thread": str(thread),
                                  "node": str(node), "summary": str(summary)})


# ---------------------------------------------------------------- logging
class ListHandler(logging.Handler):
    """Collects formatted log lines in a list (instead of writing them to stderr)."""

    def __init__(self, lines: list[str]):
        super().__init__()
        self.lines = lines

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def setup_workflow_logging(lines: list[str], level: int = logging.INFO, timestamps: bool = True) -> logging.Logger:
    """A logger for one run. Its lines go to `lines`, in the notebook's readable format."""
    log = logging.Logger("workflow.debug")        # a private instance: not registered, so nothing is shared
    handler = ListHandler(lines)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s" if timestamps else "%(message)s"))
    log.addHandler(handler)
    log.setLevel(level)
    return log


def summarize_update(node: str, payload: Any) -> str:
    """Short, human-readable summary of one node's write to state."""
    if not isinstance(payload, dict):
        return repr(payload)[:240]

    if node == "llm":
        msgs = payload.get("messages") or []
        msg = msgs[-1] if msgs else None
        if isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            if calls:
                names = [
                    c.get("name", "?") if isinstance(c, dict) else getattr(c, "name", "?")
                    for c in calls
                ]
                return f"llm → tool_calls={names}"
            preview = (msg.content or "")[:160].replace("\n", " ")
            return f"llm → final answer preview: {preview!r}"

    if node == "tools":
        msgs = payload.get("messages") or []
        bits: list[str] = []
        for m in msgs[-4:]:
            c = getattr(m, "content", "")
            bits.append(f"{m.__class__.__name__}:{str(c)[:120]!r}")
        return "tools → " + " | ".join(bits)

    return str(payload)[:240]


def log_state_transition(log: logging.Logger, run_label: str, thread_id: str, step_index: int, update: dict,
                         log_format: str = LOG_FORMAT) -> None:
    """Log each LangGraph update chunk as one line per node."""
    for node_name, delta in update.items():
        summary = summarize_update(node_name, delta)
        log.info(render_log_line(log_format, run=run_label, step=step_index, thread=thread_id,
                                 node=node_name, summary=summary))


def run_tracked(app, run_label: str, thread_id: str, user_text: str, *, log_format: str = LOG_FORMAT,
                recursion_limit: int = RECURSION_LIMIT, on_step=None) -> dict:
    """Stream the graph, log transitions, return node order + final checkpoint view."""
    user_text = user_text.strip()[:MAX_PROMPT_CHARS]
    cfg: dict = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    initial = {"messages": [HumanMessage(content=user_text)]}
    log_lines: list[str] = []
    log = setup_workflow_logging(log_lines)
    node_sequence: list[str] = []
    updates: list[dict] = []
    error = None
    try:
        for step, update in enumerate(app.stream(initial, config=cfg, stream_mode="updates")):
            for node_name in update:
                node_sequence.append(node_name)
            updates.append(update)
            log_state_transition(log, run_label, thread_id, step, update, log_format)
            if on_step:
                on_step(step, list(update))
    except GraphRecursionError as e:
        error = str(e).split("\n")[0]
    final = app.get_state(cfg)
    return {"config": cfg, "node_sequence": tuple(node_sequence), "final_state": final,
            "run_label": run_label, "thread_id": thread_id, "prompt": user_text,
            "log_lines": log_lines, "updates": updates, "error": error}


def replay_log(result: dict, log_format: str) -> list[str]:
    """Send a finished run's stored updates through `log_state_transition` again, with another format. No model call."""
    lines: list[str] = []
    log = setup_workflow_logging(lines, timestamps=False)
    for step, update in enumerate(result["updates"]):
        log_state_transition(log, result["run_label"], result["thread_id"], step, update, log_format)
    return lines


# ---------------------------------------------------------------- comparing two runs
def tool_calls_of(result: dict) -> list[dict[str, Any]]:
    """Every tool call of a run, with its arguments and the tool's result."""
    messages = (result["final_state"].values or {}).get("messages") or []
    results = {getattr(m, "tool_call_id", None): m.content for m in messages if getattr(m, "type", "") == "tool"}
    calls = []
    for m in messages:
        for c in (getattr(m, "tool_calls", None) or []) if isinstance(m, AIMessage) else []:
            calls.append({"tool": c.get("name"), "args": json.dumps(c.get("args") or {}, ensure_ascii=False),
                          "result": str(results.get(c.get("id"), ""))[:200]})
    return calls


def final_answer_of(result: dict) -> str:
    messages = (result["final_state"].values or {}).get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls:
        return last.content if isinstance(last.content, str) else str(last.content)
    return ""


def compare_runs(a: dict, b: dict) -> dict[str, Any]:
    """Structural stability: same nodes in the same order, same tools with the same arguments."""
    calls_a, calls_b = tool_calls_of(a), tool_calls_of(b)
    answer_a, answer_b = final_answer_of(a), final_answer_of(b)
    return {
        "same_path": a["node_sequence"] == b["node_sequence"],
        "same_tools": [c["tool"] for c in calls_a] == [c["tool"] for c in calls_b],
        "same_args": [(c["tool"], c["args"]) for c in calls_a] == [(c["tool"], c["args"]) for c in calls_b],
        "same_answer": answer_a.strip() == answer_b.strip(),
        "calls_a": calls_a, "calls_b": calls_b, "answer_a": answer_a, "answer_b": answer_b,
    }


# ---------------------------------------------------------------- checkpoints
def checkpoint_timeline(app, cfg: dict) -> list[dict[str, Any]]:
    """
    The notebook's `print_checkpoint_timeline`, as rows: `get_state_history` walks backward
    from the latest snapshot, so it is reversed here to read oldest -> newest.
    """
    hist = list(app.get_state_history(cfg))
    rows = []
    for i, snap in enumerate(reversed(hist)):
        vals = snap.values or {}
        msgs = vals.get("messages") or []
        last = msgs[-1] if msgs else None
        tail = ""
        if last is not None:
            tail = str(getattr(last, "content", "") or "")[:100].replace("\n", " ")
            if not tail and getattr(last, "tool_calls", None):
                tail = "tool_calls=" + str([c.get("name") for c in last.tool_calls])
        meta = getattr(snap, "metadata", None) or {}
        rows.append({
            "#": i,
            "step": meta.get("step") if isinstance(meta, dict) else None,
            "source": meta.get("source") if isinstance(meta, dict) else None,
            "next": ", ".join(snap.next) if snap.next else "(end)",
            "messages": len(msgs),
            "last message type": last.__class__.__name__ if last is not None else "",
            "last_msg_preview": tail,
        })
    return rows
