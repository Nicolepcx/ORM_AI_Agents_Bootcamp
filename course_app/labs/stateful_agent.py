"""
Day 1 · Session 1: a stateful LangGraph agent with one tool.

Adapted from DAY_1_HANDS_ON_SESSION_1_langgraph_web_search.ipynb. The graph, the state and
the router are the notebook's; only the search backend differs (OpenRouter instead of the
OpenAI Responses API, see core/websearch.py).
"""

from typing import Annotated, Any, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from core import code_input, llm, websearch

RECURSION_LIMIT = 6   # as in the notebook: a runaway loop is stopped after 6 steps

TURN_1 = (
    "Use one web search to find the 3 latest news items about AI agents. "
    "For each item include: headline, source, date (if available), and one-line takeaway. "
    "Then add a short overall findings summary (2-3 bullets) and include source URLs."
)
TURN_2 = "Now rewrite the findings summary for execs in 3 short bullets. No new search."

SYSTEM_RULES = (
    "You can use only one tool: web_search. "
    "For each user turn, call the tool at most once if needed, then provide a final concise answer. "
    "Do not perform repeated searches unless the user explicitly asks."
)

# The wiring exactly as in the notebook. This is what the editor in the lab starts from.
DEFAULT_WIRING = '''\
workflow.add_node("llm", llm_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "llm")
workflow.add_conditional_edges("llm", route_after_llm, {"tools": "tools", END: END})
workflow.add_edge("tools", "llm")
'''

NODE_FUNCTIONS = {"llm": ["llm_node"], "tools": ["tool_node"]}
ROUTERS = ["route_after_llm"]


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


def make_search_tool(budget: llm.Budget, tool_spec: dict[str, Any] | None = None):
    """The agent's one tool. `tool_spec` is the search configuration you tune in the TODO."""

    @tool("web_search")
    def web_search(query: str) -> dict:
        """Search the web and return a short grounded answer plus its sources."""
        return websearch.run_search(query, budget, tool_spec)

    return web_search


def route_after_llm(state: AgentState):
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    return "tools" if calls else END


def build_app(chat_model, search_tool, wiring: code_input.Wiring):
    """
    Build and compile the graph from a wiring (the `add_node` / `add_edge` lines).
    Raises ValueError, like LangGraph does, if the wiring isn't a valid graph.
    """
    bound = chat_model.bind_tools([search_tool], tool_choice="auto")

    def llm_node(state: AgentState) -> AgentState:
        msgs = [SystemMessage(content=SYSTEM_RULES), *state["messages"]]
        ai = bound.invoke(msgs)
        return {"messages": [ai]}

    tool_node = ToolNode(tools=[search_tool])
    functions = {"llm_node": llm_node, "tool_node": tool_node}
    routers = {"route_after_llm": route_after_llm}

    workflow = StateGraph(AgentState)
    for name, fn in wiring.nodes.items():
        workflow.add_node(name, functions[fn])
    for a, b in wiring.edges:
        workflow.add_edge(START if a == code_input.START else a, END if b == code_input.END else b)
    for src, router, mapping in wiring.conditionals:
        path_map = None
        if mapping:
            path_map = {(END if k == code_input.END else k): (END if v == code_input.END else v)
                        for k, v in mapping.items()}
        workflow.add_conditional_edges(START if src == code_input.START else src, routers[router], path_map)
    return workflow.compile(checkpointer=MemorySaver())


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def run_turn(app, thread_id: str, text: str, on_step=None) -> dict[str, Any]:
    """
    One user turn. Streams node by node so the path through the graph is visible.

    `on_step(step_number, node_name)` is called after each node, for live progress.

    Returns {"steps": [(node, new_messages)], "final": str, "spiralled": bool, "error": str | None}
    """
    steps: list[tuple[str, list[BaseMessage]]] = []
    result: dict[str, Any] = {"steps": steps, "final": "", "spiralled": False, "error": None}
    try:
        for update in app.stream({"messages": [HumanMessage(content=text)]}, config=thread_config(thread_id),
                                 stream_mode="updates"):
            for node, payload in update.items():
                steps.append((node, list((payload or {}).get("messages", []))))
                if on_step:
                    on_step(len(steps), node)
    except GraphRecursionError as e:
        result["spiralled"] = True
        result["error"] = str(e).split("\n")[0]
    snapshot = app.get_state(thread_config(thread_id))
    messages = snapshot.values.get("messages", [])
    result["messages_in_thread"] = len(messages)
    if messages and not result["spiralled"]:
        last = messages[-1]
        result["final"] = last.content if isinstance(last.content, str) else str(last.content)
    return result


def sources_of(steps: list[tuple[str, list[BaseMessage]]]) -> list[dict[str, str]]:
    """Every source the search tool returned during a turn."""
    import json

    out, seen = [], set()
    for node, messages in steps:
        for m in messages:
            if getattr(m, "type", "") != "tool":
                continue
            try:
                data = json.loads(m.content) if isinstance(m.content, str) else m.content
            except (ValueError, TypeError):
                continue
            for src in (data or {}).get("sources", []) if isinstance(data, dict) else []:
                if src.get("url") and src["url"] not in seen:
                    seen.add(src["url"])
                    out.append(src)
    return out


def count_nodes(steps: list[tuple[str, list[BaseMessage]]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node, _ in steps:
        counts[node] = counts.get(node, 0) + 1
    return counts
