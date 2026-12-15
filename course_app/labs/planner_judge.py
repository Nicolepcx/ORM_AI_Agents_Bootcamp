"""
Day 1 · Session 2: a single LLM call vs a planner + judge workflow.

Adapted from DAY_1_HANDS_ON_SESSION_2_ToT.ipynb. The payloads, the state, the prompts, the four
nodes and the graph wiring are the notebook's. What differs:
  - models run through OpenRouter (see core/llm.py) and are passed in instead of being globals
  - `internet_search` uses core/websearch.py instead of the OpenAI Responses API
  - the number of searches per run is capped
"""

import json
import time
import uuid
from typing import Annotated, Any, Callable, List, TypedDict
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from core import llm, websearch

TOPIC = "AI Agents for Developers: From LLMs to Tool-Using Systems"
ALT_TOPIC = "Evaluating RAG pipelines: what to measure before you ship"

MAX_SEARCHES = {"focused": 2, "broad": 3}   # the notebook's broad run does 3 to 5 searches; the lab stops at 3
RECURSION_LIMIT = 40                        # as in the notebook; the graph is linear, so 4 steps are used
SNIPPET_CHARS = 1200

# The wiring exactly as in the notebook's `build_planner_app`.
WIRING = '''\
g.add_node("propose", propose_options)
g.add_node("reflect", reflect_and_select)
g.add_node("research", research_node_fn)
g.add_node("draft", draft_outline_and_intro)

g.add_edge(START, "propose")
g.add_edge("propose", "reflect")
g.add_edge("reflect", "research")
g.add_edge("research", "draft")
g.add_edge("draft", END)
'''
NODE_FUNCTIONS = {"propose": ["propose_options"], "reflect": ["reflect_and_select"],
                  "research": ["research_node_fn"], "draft": ["draft_outline_and_intro"]}
NODE_ROLE = {"propose": "generator (small model)", "reflect": "judge (stronger model)",
             "research": "researcher (small model + web search)", "draft": "writer (small model)"}


# ---------------------------------------------------------------- structured payloads (Pydantic v2)
class Option(BaseModel):
    title: str
    audience: str
    angle: str
    outline: List[str] = Field(min_length=5, max_length=5)
    rationale: str


class OptionsPayload(BaseModel):
    options: List[Option] = Field(min_length=3, max_length=3)


class ChoicePayload(BaseModel):
    choice_index: int = Field(ge=0, le=2)
    rationale: str


class Queries(BaseModel):
    queries: List[str] = Field(min_length=1, max_length=2)


class BroadQueries(BaseModel):
    queries: List[str] = Field(min_length=3, max_length=5)


# ---------------------------------------------------------------- state
class BlogState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    topic: str
    options_json: str | None
    choice_json: str | None
    sources_json: str | None
    draft: str | None


def _text(content: Any) -> str:
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else str(content)


# ---------------------------------------------------------------- tool: internet_search
def make_internet_search(budget: llm.Budget, max_searches: int, search_log: list[dict[str, Any]]):
    """
    The researcher's tool. Every call is recorded in `search_log`, and calls beyond
    `max_searches` return an empty result instead of searching.
    """

    @tool("internet_search")
    def internet_search(query: str) -> str:
        """Search the web. Returns compact JSON: a short summary plus the result links."""
        if len(search_log) >= max_searches:
            return "[]"
        entry: dict[str, Any] = {"query": query, "sources": [], "error": None}
        search_log.append(entry)
        try:
            found = websearch.run_search(query, budget, websearch.search_tool_spec(max_results=3), max_tokens=700)
        except llm.BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - like the notebook: a failed search yields no results, the run goes on
            entry["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            return "[]"
        entry["sources"] = found["sources"]
        return json.dumps({
            "summary": found["answer"][:SNIPPET_CHARS],
            "results": [{"title": s["title"], "link": s["url"],
                         "source": urlparse(s["url"]).netloc.removeprefix("www.")} for s in found["sources"][:5]],
        }, ensure_ascii=False)

    return internet_search


# ---------------------------------------------------------------- baseline: one call, no hand-offs
def run_single_llm(baseline_llm, topic: str) -> str:
    prompt = (
        "You are a senior technical writer. Create a developer-focused blog post plan on this topic:\n"
        f"{topic}\n\n"
        "Return:\n"
        "1) Final title\n"
        "2) Audience sentence\n"
        "3) 5-section outline (2-3 bullets each)\n"
        "4) 150-200 word intro\n\n"
        "Do everything in one shot without separate planning, judging, or external research."
    )
    return _text(baseline_llm.invoke(prompt).content)


# ---------------------------------------------------------------- nodes
def make_nodes(gen_llm, judge_llm, research_llm, writer_llm, internet_search, max_searches: int) -> dict[str, Callable]:
    """The notebook's node functions. The models and the search tool are passed in instead of being globals."""

    def propose_options(state: BlogState) -> BlogState:
        """Generator (small): propose 3 creative approaches (ToT-style branching)."""
        proposer = gen_llm.with_structured_output(OptionsPayload)
        prompt = (
            "Generate exactly 3 distinct approaches for a developer-focused blog on:\n"
            f"{state['topic']}\n\nFor each option, provide: title, audience, angle, "
            "a 5-bullet outline, and a concise rationale."
        )
        payload: OptionsPayload = proposer.invoke(prompt)
        options_json = payload.model_dump_json()
        return {
            "options_json": options_json,
            "messages": [AIMessage(content=options_json)],
        }

    def reflect_and_select(state: BlogState) -> BlogState:
        """Judge (stronger): critique options and select best one."""
        chooser = judge_llm.with_structured_output(ChoicePayload)
        eval_prompt = (
            "Evaluate the 3 approaches for clarity, originality, developer relevance, "
            "and feasibility under time constraints. Pick ONE by index 0..2 and justify.\n\n"
            f"Options JSON:\n{state['options_json']}"
        )
        choice: ChoicePayload = chooser.invoke(eval_prompt)
        opts = json.loads(state["options_json"])["options"]
        choice.choice_index = max(0, min(choice.choice_index, len(opts) - 1))
        choice_json = choice.model_dump_json()
        return {
            "choice_json": choice_json,
            "messages": [AIMessage(content=choice_json)],
        }

    def research_with_tools(state: BlogState) -> BlogState:
        """Focused researcher: gather only minimal evidence for selected option."""
        selected = json.loads(state["choice_json"])
        selected_idx = selected["choice_index"]
        chosen_option = json.loads(state["options_json"])["options"][selected_idx]

        q_llm = research_llm.with_structured_output(Queries)
        q_payload: Queries = q_llm.invoke(
            "You are supporting a writer, not exploring the whole space. "
            "Create only 1 or 2 focused web queries that gather evidence for the SINGLE chosen blog direction below. "
            "Avoid broad surveys, random examples, or searches that expand beyond the selected angle.\n\n"
            f"Topic: {state['topic']}\n"
            f"Chosen title: {chosen_option['title']}\n"
            f"Chosen audience: {chosen_option['audience']}\n"
            f"Chosen angle: {chosen_option['angle']}\n"
            f"Chosen outline: {json.dumps(chosen_option['outline'], ensure_ascii=False)}"
        )

        findings = []
        for q in q_payload.queries[:max_searches]:
            res = internet_search.invoke({"query": q})
            try:
                findings.append({"query": q, "results": json.loads(res)})
            except Exception:
                findings.append({"query": q, "results": []})

        synth = research_llm.invoke([
            (
                "system",
                "Return JSON only. Summarize only the evidence most useful for writing the chosen blog direction. "
                "Prefer 2 to 4 citations total, not a large source dump."
            ),
            HumanMessage(
                content=(
                    f"Chosen option:\n{json.dumps(chosen_option, ensure_ascii=False)}\n\n"
                    f"Search findings:\n{json.dumps(findings, ensure_ascii=False)}"
                )
            )
        ])
        sources_json = _text(synth.content)
        return {
            "sources_json": sources_json,
            "messages": [AIMessage(content=sources_json)],
        }

    def research_with_tools_broad(state: BlogState) -> BlogState:
        """Broad researcher: intentionally explore wider source space for comparison."""
        q_llm = research_llm.with_structured_output(BroadQueries)
        q_payload: BroadQueries = q_llm.invoke(
            "Propose 3 to 5 precise web queries (docs/repos/papers/blog posts) to support the chosen approach.\n"
            f"Topic: {state['topic']}\nOptions: {state['options_json']}\nChoice: {state['choice_json']}"
        )

        findings = []
        for q in q_payload.queries[:max_searches]:      # lab cap: the notebook runs all 3 to 5
            res = internet_search.invoke({"query": q})
            try:
                findings.append({"query": q, "results": json.loads(res)})
            except Exception:
                findings.append({"query": q, "results": []})

        synth = research_llm.invoke([
            ("system", "Return JSON only."),
            HumanMessage(content=json.dumps(findings, ensure_ascii=False))
        ])
        sources_json = _text(synth.content)
        return {
            "sources_json": sources_json,
            "messages": [AIMessage(content=sources_json)],
        }

    def draft_outline_and_intro(state: BlogState) -> BlogState:
        """Writer (small): outline + intro from chosen plan and sources."""
        system = (
            "You are a senior technical writer. Using the chosen approach and sources, produce:\n"
            "1) Final title\n2) Audience sentence\n3) 5-section outline (2-3 bullets each)\n"
            "4) 150-200 word intro. Be clear, concrete, and avoid hype."
        )
        ai = writer_llm.invoke([
            ("system", system),
            HumanMessage(content=f"Choice:\n{state['choice_json']}\n\nSources:\n{state['sources_json']}")
        ])
        return {
            "draft": _text(ai.content),
            "messages": [ai],
        }

    return {"propose_options": propose_options, "reflect_and_select": reflect_and_select,
            "research_with_tools": research_with_tools, "research_with_tools_broad": research_with_tools_broad,
            "draft_outline_and_intro": draft_outline_and_intro}


# ---------------------------------------------------------------- graph wiring
def build_planner_app(nodes: dict[str, Callable], research_node_fn: Callable):
    g = StateGraph(BlogState)
    g.add_node("propose", nodes["propose_options"])
    g.add_node("reflect", nodes["reflect_and_select"])
    g.add_node("research", research_node_fn)
    g.add_node("draft", nodes["draft_outline_and_intro"])

    g.add_edge(START, "propose")
    g.add_edge("propose", "reflect")
    g.add_edge("reflect", "research")
    g.add_edge("research", "draft")
    g.add_edge("draft", END)
    return g.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------- run and compare (with timing)
def run_baseline(baseline_llm, topic: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    output = run_single_llm(baseline_llm, topic)
    return {"label": "single", "topic": topic, "draft": output, "elapsed": time.perf_counter() - t0,
            "llm_calls": 1, "searches": [], "handoffs": 0, "final_state": None, "trace": []}


def run_planner(models: dict[str, Any], budget: llm.Budget, topic: str, label: str,
                on_step: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    """
    One planner run. `label` is "focused" or "broad" and picks the research node and the search cap.
    `models` holds the four role models: gen, judge, research, writer.

    `on_step(node, seconds_for_that_node)` is called after each node, for live progress.
    """
    max_searches = MAX_SEARCHES[label]
    search_log: list[dict[str, Any]] = []
    internet_search = make_internet_search(budget, max_searches, search_log)
    nodes = make_nodes(models["gen"], models["judge"], models["research"], models["writer"],
                       internet_search, max_searches)
    research_node_fn = nodes["research_with_tools"] if label == "focused" else nodes["research_with_tools_broad"]
    app_obj = build_planner_app(nodes, research_node_fn)

    cfg = {"configurable": {"thread_id": f"{label}-{uuid.uuid4()}"}, "recursion_limit": RECURSION_LIMIT}
    initial: BlogState = {
        "messages": [HumanMessage(content="Plan a blog post about AI agents for developers.")],
        "topic": topic,
        "options_json": None,
        "choice_json": None,
        "sources_json": None,
        "draft": None,
    }

    calls_before = budget.used
    trace: list[dict[str, Any]] = []
    t0 = last = time.perf_counter()
    for update in app_obj.stream(initial, config=cfg, stream_mode="updates"):
        for node, payload in update.items():
            now = time.perf_counter()
            trace.append({"node": node, "seconds": now - last, "keys": list((payload or {}).keys())})
            if on_step:
                on_step(node, now - last)
            last = now
    elapsed = time.perf_counter() - t0
    final_state = dict(app_obj.get_state(cfg).values)
    final_state.pop("messages", None)
    return {"label": label, "topic": topic, "draft": final_state.get("draft") or "", "elapsed": elapsed,
            "llm_calls": budget.used - calls_before - len(search_log),   # each search is charged once too
            "searches": search_log, "handoffs": 3, "final_state": final_state, "trace": trace}


# ---------------------------------------------------------------- hand-off inspection
def handoffs(final_state: dict) -> list[tuple[str, str]]:
    """The notebook's `_show_handoffs`, as data: what was handed from one stage to the next."""
    return [
        ("[1] propose -> reflect", final_state.get("options_json") or ""),
        ("[2] reflect -> research", final_state.get("choice_json") or ""),
        ("[3] research -> draft", final_state.get("sources_json") or ""),
        ("[4] final draft", final_state.get("draft") or ""),
    ]


def chosen_option(final_state: dict) -> tuple[int, dict[str, Any]] | None:
    try:
        idx = json.loads(final_state["choice_json"])["choice_index"]
        return idx, json.loads(final_state["options_json"])["options"][idx]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
