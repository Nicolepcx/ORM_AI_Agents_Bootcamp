"""
Day 1 · Session 4: from one agent to a hierarchical agent team.

Adapted from DAY_1_HANDS_ON_SESSION_4_hierarchical_agent_teams.ipynb. State, prompts, nodes,
router and wiring are the notebook's. What differs in the lab:

  - no `python_repl_tool`: model-written code is never executed on the server
  - the frontend specialist's file tools write to an in-memory `ProjectFiles` owned by one run,
    never to disk (at most MAX_FILES files of MAX_FILE_BYTES each)
  - the two skills are read from labs/data/ instead of Google Drive
  - `internet_search` runs through OpenRouter (core/websearch.py) and is capped per run
  - the frontend agent is bounded by FRONTEND_RECURSION_LIMIT

Nothing in this module touches Streamlit: models, budget and the per-run context are passed in.
"""

import html as html_lib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from core import code_input, llm, websearch

_DATA = Path(__file__).resolve().parent / "data"
CONSULTING_SKILL = (_DATA / "SKILL_consulting.md").read_text(encoding="utf-8")
FRONTEND_SKILL = (_DATA / "SKILL_frontend.md").read_text(encoding="utf-8")

# ---------------------------------------------------------------- caps (lab only)
SINGLE_MAX_SEARCHES = 2            # single agent: at most 2 web searches
SINGLE_RECURSION_LIMIT = 8         # as in the notebook
CONSULTING_MAX_QUERIES = 2         # notebook: 3
FRONTEND_MAX_QUERIES = 1           # notebook: 2
FRONTEND_RECURSION_LIMIT = 12      # model, tools, model, ... : at most 6 model calls (notebook: 8)
MULTI_RECURSION_LIMIT = 6          # as in the notebook: lead, consulting, frontend, synthesizer
MAX_FILES = 4
MAX_FILE_BYTES = 20_000
ALLOWED_SUFFIXES = (".html", ".css", ".js", ".md", ".txt", ".json", ".svg")

# ---------------------------------------------------------------- the notebook's requests
SINGLE_AGENT_PROMPT = """
Create a short strategy brief for launching an AI study assistant.

You need to:
1. Identify recent market signals or competitor moves.
2. Summarize the main user pain points.
3. Recommend a positioning angle.
4. Draft a short executive summary.

Keep the final answer structured and include source URLs.
""".strip()

MULTI_AGENT_PROMPT = """
Create a consulting-grade launch recommendation for an AI study assistant.

You need to:
1. Research recent market signals or competitor moves.
2. Summarize the main user pain points.
3. Recommend a positioning angle.
4. Build a simple landing page for a learning platform, not a webpage version of the consulting report.
5. Use only the relevant strategic handoff from the report plus separate learning-platform UX guidance.
6. Produce both the consulting report and the frontend implementation.
""".strip()

SIMPLE_PROMPT = "In one sentence: what is a landing page?"

SINGLE_AGENT_SYSTEM = """
You are one agent responsible for the full task.

You may use the `internet_search` tool when helpful.
You must handle planning, research, synthesis, and writing yourself.
Try to produce a concise but useful answer with source URLs when available.
""".strip()

LEAD_SYSTEM = """
You are a lead agent.

If the request is simple, answer directly.
If the request is complex, route it into this fixed pipeline:
1. consulting report specialist
2. frontend implementation specialist
3. final synthesizer
""".strip()

SYNTHESIZER_SYSTEM = """
You are the final synthesizer in a hierarchical agent workflow.
Combine the consulting report and the frontend implementation outcome into one concise handoff.
Preserve source URLs when they are available.
Highlight what was researched, what was built, and what to do next.
""".strip()

FRONTEND_AGENT_PROMPT = (
    FRONTEND_SKILL
    + "\n\nYou are the frontend implementation specialist inside a hierarchical workflow. "
    + "Create a simple, polished landing page for a learning platform. "
    + "Do not turn consulting-report sections into website sections. "
    + "Use only the frontend handoff and learning-platform UX research provided to you. "
    + "Focus on conversion, clarity, trust, and product UX for a student-facing learning platform. "
    + "You must create `index.html` and may also create `styles.css` and `app.js`. "
    + "Use the tools to write files, verify the file list, and finish with a concise summary of what you created."
)

# ---------------------------------------------------------------- wiring
# The single-agent baseline, exactly as in the notebook.
SINGLE_WIRING = code_input.Wiring(
    nodes={"agent": "single_agent_node", "tools": "ToolNode"},
    edges=[(code_input.START, "agent"), ("tools", "agent")],
    conditionals=[("agent", "route_after_single_agent", {"tools": "tools", code_input.END: code_input.END})],
)

_NODES_AND_TODO = '''\
multi_agent_graph.add_node("lead", lead_agent_node)
multi_agent_graph.add_node("consulting_specialist", consulting_specialist_node)
multi_agent_graph.add_node("frontend_specialist", frontend_specialist_node)
multi_agent_graph.add_node("synthesizer", synthesizer_node)

# TODO add a lead agent as an edge
'''
_LEAD_EDGES = '''\
multi_agent_graph.add_edge(START, "lead")

multi_agent_graph.add_conditional_edges(
    "lead",
    route_after_lead,
    {"consulting_specialist": "consulting_specialist", END: END},
)
'''
_SPECIALIST_EDGES = '''\
multi_agent_graph.add_edge("consulting_specialist", "frontend_specialist")
multi_agent_graph.add_edge("frontend_specialist", "synthesizer")
multi_agent_graph.add_edge("synthesizer", END)
'''

# What the editor starts from: every node and the specialist edges, but nothing leads to the lead agent.
TODO_WIRING = _NODES_AND_TODO + "\n\n" + _SPECIALIST_EDGES
# The notebook's solution.
REFERENCE_WIRING = _NODES_AND_TODO + _LEAD_EDGES + _SPECIALIST_EDGES
# Only the lines that are missing (shown as the solution in the hint ladder).
LEAD_EDGES_SOLUTION = _LEAD_EDGES

NODE_FUNCTIONS = {
    "lead": ["lead_agent_node"],
    "consulting_specialist": ["consulting_specialist_node"],
    "frontend_specialist": ["frontend_specialist_node"],
    "synthesizer": ["synthesizer_node"],
}
ROUTERS = ["route_after_lead"]
NODE_LABELS = {
    "lead": "Lead Agent",
    "consulting_specialist": "Consulting Report\\nSpecialist",
    "frontend_specialist": "Frontend Implementation\\nSpecialist",
    "synthesizer": "Final Synthesis",
}


# ---------------------------------------------------------------- state and schemas (the notebook's)
class SingleAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


class LeadDecision(BaseModel):
    is_complex: bool = Field(
        ..., description="Whether the request needs the specialist pipeline."
    )
    direct_answer: str = Field(
        default="", description="Used only if the request is simple enough to answer directly."
    )
    reason: str = Field(
        default="", description="Short explanation for the routing choice."
    )


class SearchQueries(BaseModel):
    queries: list[str] = Field(
        default_factory=list,
        description="One to three focused web-search queries.",
    )


class FrontendHandoff(BaseModel):
    product_name: str = Field(..., description="Product or brand name to use on the landing page.")
    target_audience: str = Field(..., description="Primary audience for the learning platform.")
    core_value_proposition: str = Field(..., description="Short value proposition for the product.")
    top_pain_points: list[str] = Field(default_factory=list, description="Top user pain points relevant to product UX.")
    trust_requirements: list[str] = Field(default_factory=list, description="Trust-building requirements the UI should communicate.")
    primary_cta: str = Field(..., description="Main call to action for the landing page.")
    secondary_cta: str = Field(default="", description="Optional secondary CTA.")
    ux_notes: list[str] = Field(default_factory=list, description="Landing page UX notes, not report sections.")


class MultiAgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    request: str
    lead_decision: dict          # lab addition: the lead's routing decision, kept so you can inspect it
    consulting_report: str
    frontend_handoff: str
    frontend_research: str
    frontend_summary: str
    frontend_files: list[str]
    final_answer: str


# ---------------------------------------------------------------- per-run objects
class ProjectFiles:
    """
    The frontend specialist's working directory, held in memory.

    The notebook writes to `generated_frontend/` on disk. In the lab every run gets its own
    `ProjectFiles`, nothing touches the server's file system, and the size is limited.
    """

    def __init__(self, max_files: int = MAX_FILES, max_bytes: int = MAX_FILE_BYTES):
        self.max_files, self.max_bytes = max_files, max_bytes
        self.files: dict[str, str] = {}

    @staticmethod
    def clean(path: str) -> str | None:
        """A plain relative file name such as `index.html` or `assets/app.js`, or None if it isn't one."""
        path = (path or "").strip().replace("\\", "/")
        for prefix in ("./", "generated_frontend/"):
            while path.startswith(prefix):
                path = path[len(prefix):]
        if (not path or len(path) > 60 or path.startswith("/") or ".." in path.split("/")
                or not re.fullmatch(r"[A-Za-z0-9._/-]+", path) or not path.lower().endswith(ALLOWED_SUFFIXES)):
            return None
        return path

    def write(self, path: str, content: str) -> str:
        name = self.clean(path)
        if name is None:
            return (f"Refused: '{path}' is not an allowed file name. Use a simple relative name ending in "
                    f"one of {', '.join(ALLOWED_SUFFIXES)}.")
        size = len((content or "").encode("utf-8"))
        if size > self.max_bytes:
            return f"Refused: {name} is {size} bytes, the limit is {self.max_bytes}. Write a shorter version."
        if name not in self.files and len(self.files) >= self.max_files:
            return f"Refused: the project already has {self.max_files} files, which is the limit."
        self.files[name] = content or ""
        return f"Wrote generated_frontend/{name} ({size} bytes)"

    def read(self, path: str) -> str:
        name = self.clean(path)
        if name is None or name not in self.files:
            return f"No such file: {path}"
        return self.files[name]

    def list(self) -> list[str]:
        return sorted(self.files)


@dataclass
class Models:
    """The chat models of one session, created by the page and passed in (as in the notebook, one per role)."""

    lead: Any        # lead agent and single agent
    query: Any       # search-query planner
    report: Any      # consulting report, frontend handoff, final synthesis
    frontend: Any    # tool-using frontend agent


@dataclass
class RunContext:
    """Everything one run owns: its files, its log, its searches. Never shared between runs or sessions."""

    budget: llm.Budget
    files: ProjectFiles = field(default_factory=ProjectFiles)
    log: list[str] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)     # {"by": ..., "query": ..., "answer": ..., "sources": [...]}
    trace: dict[str, Any] = field(default_factory=dict)              # intermediate work worth inspecting
    on_log: Callable[[str], None] | None = None

    def log_step(self, message: str) -> None:
        self.log.append(message)
        if self.on_log:
            self.on_log(message)

    def internet_search(self, query: str, by: str) -> dict:
        """The notebook's `internet_search`, through OpenRouter's web search."""
        result = websearch.run_search(query, self.budget)
        self.searches.append({"by": by, **result})
        return result


def preview_text(text, limit: int = 160) -> str:
    if not isinstance(text, str):
        text = str(text)
    one_line = " ".join(text.split())
    return one_line[:limit] + ("..." if len(one_line) > limit else "")


def _text(content: Any) -> str:
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else str(content)


# ---------------------------------------------------------------- Part 1: the single agent
def route_after_single_agent(state: SingleAgentState):
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    return "tools" if calls else END


def build_single_agent_app(models: Models, ctx: RunContext):
    """One agent, one search tool. It plans, researches, synthesizes and writes on its own."""
    lock, started = threading.Lock(), {"n": 0}

    @tool("internet_search")
    def internet_search(query: str) -> dict:
        """Run a web search and return a compact answer with sources."""
        with lock:                       # the model may ask for several searches at once; they run in parallel
            started["n"] += 1
            number = started["n"]
        if number > SINGLE_MAX_SEARCHES:
            return {"query": query, "error": f"Search limit of {SINGLE_MAX_SEARCHES} reached. "
                                             "Write the final answer from the findings you already have."}
        ctx.log_step(f"[single agent] search {number}: {query}")
        return ctx.internet_search(query, by="single agent")

    single_llm = models.lead.bind_tools([internet_search])

    def single_agent_node(state: SingleAgentState) -> SingleAgentState:
        msgs = [SystemMessage(content=SINGLE_AGENT_SYSTEM), *state["messages"]]
        ai = single_llm.invoke(msgs)
        return {"messages": [ai]}

    single_agent_graph = StateGraph(SingleAgentState)
    single_agent_graph.add_node("agent", single_agent_node)
    single_agent_graph.add_node("tools", ToolNode([internet_search]))
    single_agent_graph.add_edge(START, "agent")
    single_agent_graph.add_conditional_edges(
        "agent",
        route_after_single_agent,
        {"tools": "tools", END: END},
    )
    single_agent_graph.add_edge("tools", "agent")
    return single_agent_graph.compile(checkpointer=MemorySaver())


def run_single_agent(models: Models, ctx: RunContext, prompt: str, on_step=None) -> dict[str, Any]:
    """Run the baseline and measure it: seconds, model calls, searches."""
    app = build_single_agent_app(models, ctx)
    config = {"configurable": {"thread_id": "single-agent-baseline"}, "recursion_limit": SINGLE_RECURSION_LIMIT}
    steps: list[tuple[str, list[BaseMessage]]] = []
    result: dict[str, Any] = {"kind": "single", "prompt": prompt, "steps": steps, "final": "", "error": None}
    used_before, started = ctx.budget.used, time.time()
    try:
        for update in app.stream({"messages": [HumanMessage(content=prompt)]}, config=config, stream_mode="updates"):
            for node, payload in update.items():
                steps.append((node, list((payload or {}).get("messages", []))))
                if on_step:
                    on_step(len(steps), node)
    except GraphRecursionError as e:
        result["error"] = str(e).split("\n")[0]
    messages = app.get_state(config).values.get("messages", [])
    if messages and not result["error"]:
        result["final"] = _text(messages[-1].content)
    return _measure(result, ctx, used_before, started)


def _measure(result: dict[str, Any], ctx: RunContext, used_before: int, started: float) -> dict[str, Any]:
    """Every model call and every search charges the session budget once, so the difference is the count."""
    result["seconds"] = round(time.time() - started, 1)
    result["searches"] = list(ctx.searches)
    result["search_count"] = len(ctx.searches)
    result["model_calls"] = ctx.budget.used - used_before - len(ctx.searches)
    result["log"] = list(ctx.log)
    return result


# ---------------------------------------------------------------- Part 2: helpers of the specialists
def extract_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not extract JSON object from: {preview_text(text, 300)}")
    return text[start : end + 1]


def plan_search_queries(query_llm, system_instruction: str, user_content: str, max_queries: int) -> SearchQueries:
    response = query_llm.invoke(
        [
            SystemMessage(
                content=(
                    system_instruction
                    + " Return ONLY valid JSON matching this schema: "
                    + '{"queries": ["query 1", "query 2"]}'
                    + ". No prose, no markdown fences, no explanation."
                )
            ),
            HumanMessage(content=user_content),
        ]
    )

    raw = _text(response.content if hasattr(response, "content") else response)
    try:
        parsed = SearchQueries.model_validate_json(raw)
    except Exception:
        parsed = SearchQueries.model_validate_json(extract_json_object(raw))

    cleaned = [query.strip() for query in parsed.queries if isinstance(query, str) and query.strip()]
    if not cleaned:
        raise ValueError(f"Query planner returned no usable queries: {preview_text(raw, 300)}")
    return SearchQueries(queries=cleaned[:max_queries])


def build_search_context(models: Models, ctx: RunContext, request: str) -> str:
    ctx.log_step("[consulting] planning search queries")
    query_plan = plan_search_queries(
        models.query,
        system_instruction=(
            f"Generate one to {CONSULTING_MAX_QUERIES} focused web-search queries that help a consulting specialist "
            "write a consulting-grade launch report with market signals, competitors, and user pain points."
        ),
        user_content=request,
        max_queries=CONSULTING_MAX_QUERIES,
    )

    queries = query_plan.queries[:CONSULTING_MAX_QUERIES]
    for index, query in enumerate(queries, start=1):
        ctx.log_step(f"[consulting] search {index}: {query}")
    # The notebook runs the searches one after another; the lab runs them side by side to save time.
    with ThreadPoolExecutor(max_workers=max(len(queries), 1)) as pool:
        findings = list(pool.map(lambda q: ctx.internet_search(q, by="consulting specialist"), queries))
    ctx.log_step(f"[consulting] {len(findings)} search(es) complete")

    return json.dumps(findings, indent=2)


def build_frontend_handoff(models: Models, ctx: RunContext, consulting_report: str) -> FrontendHandoff:
    ctx.log_step("[frontend] extracting product and UX handoff from consulting report")
    return models.report.with_structured_output(FrontendHandoff).invoke(
        [
            SystemMessage(
                content=(
                    "Extract only the minimum product strategy inputs that a frontend designer should use. "
                    "Do not preserve the report structure. Focus on audience, value proposition, pain points, trust signals, CTAs, and UX notes."
                )
            ),
            HumanMessage(content=consulting_report),
        ]
    )


def build_frontend_research_context(models: Models, ctx: RunContext, request: str,
                                    frontend_handoff: FrontendHandoff) -> str:
    ctx.log_step("[frontend] planning UX research queries")
    query_plan = plan_search_queries(
        models.query,
        system_instruction=(
            "Generate one focused web-search query about good landing-page UI/UX for learning platforms, "
            "student-facing edtech products, onboarding clarity, trust signals, and conversion best practices."
        ),
        user_content=(
            f"Request: {request}\n"
            f"Product: {frontend_handoff.product_name}\n"
            f"Audience: {frontend_handoff.target_audience}\n"
            f"Value proposition: {frontend_handoff.core_value_proposition}"
        ),
        max_queries=FRONTEND_MAX_QUERIES,
    )

    findings = []
    for index, query in enumerate(query_plan.queries[:FRONTEND_MAX_QUERIES], start=1):
        ctx.log_step(f"[frontend] UX search {index}: {query}")
        result = ctx.internet_search(query, by="frontend specialist")
        findings.append(result)
        ctx.log_step(f"[frontend] UX search {index} complete")

    return json.dumps(findings, indent=2)


def make_file_tools(files: ProjectFiles) -> list:
    """The frontend specialist's tools. Same names as in the notebook, but they write to this run's memory."""

    @tool("write_project_file")
    def write_project_file(path: str, content: str) -> str:
        """Write a file inside the generated_frontend working directory."""
        return files.write(path, content)

    @tool("read_project_file")
    def read_project_file(path: str) -> str:
        """Read a file from the generated_frontend working directory."""
        return files.read(path)

    @tool("list_project_files")
    def list_project_files() -> list[str]:
        """List files inside the generated_frontend working directory."""
        return files.list()

    return [write_project_file, read_project_file, list_project_files]


def build_frontend_agent(models: Models, files: ProjectFiles):
    """
    The tool-using frontend agent. The notebook uses `create_react_agent(...)` with a fourth tool,
    `python_repl_tool`. The lab leaves that tool out: it would run model-written code on the server.
    """
    return create_agent(models.frontend, tools=make_file_tools(files), system_prompt=FRONTEND_AGENT_PROMPT)


# ---------------------------------------------------------------- Part 2: nodes, router, graph
def route_after_lead(state: MultiAgentState):
    return END if state.get("final_answer") else "consulting_specialist"


def build_multi_agent_app(models: Models, ctx: RunContext, wiring: code_input.Wiring):
    """
    Build and compile the hierarchical workflow from a wiring (the `add_node` / `add_edge` lines).
    Raises ValueError, like LangGraph does, if the wiring isn't a valid graph.
    """
    lead_router = models.lead.with_structured_output(LeadDecision)
    log_step = ctx.log_step

    def lead_agent_node(state: MultiAgentState) -> MultiAgentState:
        request = state.get("request") or state["messages"][-1].content
        log_step("[lead] deciding whether to use specialist pipeline")

        decision = lead_router.invoke(
            [
                SystemMessage(content=LEAD_SYSTEM),
                HumanMessage(content=request),
            ]
        )
        log_step(f"[lead] is_complex={decision.is_complex} reason={preview_text(decision.reason)}")

        if not decision.is_complex:
            return {
                "request": request,
                "lead_decision": decision.model_dump(),
                "final_answer": decision.direct_answer or "This request looks simple enough to answer directly.",
            }

        return {"request": request, "lead_decision": decision.model_dump()}

    def consulting_specialist_node(state: MultiAgentState) -> MultiAgentState:
        log_step("[consulting] starting consulting report generation")
        search_context = build_search_context(models, ctx, state["request"])
        log_step("[consulting] drafting consulting report")

        prompt = f"""
Research request:
{state['request']}

External search findings:
{search_context}

Using the imported consulting skill, write a substantial consulting-grade Markdown report.
The report must include these sections:
1. Executive Summary
2. Market Signals and Competitor Moves
3. User Pain Points
4. Positioning Recommendation
5. Product and Launch Implications
6. References

Requirements:
- Use only evidence from the provided search findings.
- Preserve source URLs in the report.
- Be specific and strategic rather than generic.
- Lab limit: keep the whole report under about 700 words. No charts or images.
""".strip()

        result = models.report.invoke(
            [
                SystemMessage(content=CONSULTING_SKILL),
                HumanMessage(content=prompt),
            ]
        )
        log_step("[consulting] report complete")
        return {"consulting_report": _text(result.content)}

    def frontend_specialist_node(state: MultiAgentState) -> MultiAgentState:
        log_step("[frontend] preparing working directory")
        ctx.files.files.clear()          # the notebook deletes and recreates generated_frontend/

        frontend_handoff = build_frontend_handoff(models, ctx, state["consulting_report"])
        frontend_research = build_frontend_research_context(models, ctx, state["request"], frontend_handoff)

        prompt = f"""
Build a simple, polished landing page for a learning platform.

Original request:
{state['request']}

Frontend handoff:
{frontend_handoff.model_dump_json(indent=2)}

Learning-platform landing-page UX research:
{frontend_research}

Requirements:
- Do not mirror the consulting report structure as webpage sections.
- Use the pain points only as product insight, not as a report-style content layout.
- The page should feel like a clear, student-facing learning platform landing page, with dark/light contrasts for font and background.
- Prioritize hero clarity, trust signals, product workflow, social proof or credibility, and conversion.
- Create a real frontend implementation in the working directory.
- You must create `index.html`.
- You should also create `styles.css` and optionally `app.js`.
- Keep everything local with no build step.
- After writing files, verify the file list and finish with a short build summary.
- Lab limits: at most {ctx.files.max_files} files, each well under {ctx.files.max_bytes // 1000} kB. Write every file once and complete, all files in the same turn. No external images, fonts or scripts.
""".strip()
        # Kept for inspection: this is everything the frontend specialist gets to see.
        ctx.trace["frontend_prompt"] = prompt

        log_step("[frontend] starting tool-using frontend agent")
        frontend_agent = build_frontend_agent(models, ctx.files)
        final_state, stopped = None, False
        try:
            for event in frontend_agent.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config={"recursion_limit": FRONTEND_RECURSION_LIMIT},
                stream_mode="values",
            ):
                final_state = event
                messages = event.get("messages", []) if isinstance(event, dict) else []
                if messages:
                    last = messages[-1]
                    tool_calls = getattr(last, "tool_calls", None) or []
                    if tool_calls:
                        names = ", ".join(call.get("name", "tool") for call in tool_calls)
                        log_step(f"[frontend] tool calls -> {names}")
                    elif getattr(last, "type", "") == "ai":
                        content = _text(getattr(last, "content", ""))
                        if content:
                            log_step(f"[frontend] {preview_text(content)}")
        except GraphRecursionError:
            stopped = True
            log_step(f"[frontend] stopped by recursion_limit={FRONTEND_RECURSION_LIMIT}")

        files = ctx.files.list()
        messages = (final_state or {}).get("messages", [])
        ctx.trace["frontend_messages"] = list(messages)
        if stopped:
            summary = (f"The frontend agent was stopped by its step limit before it wrote a summary. "
                       f"Files written so far: {', '.join(files) if files else 'none'}.")
        else:
            summary = _text(messages[-1].content) if messages else ""
        log_step(f"[frontend] files created: {', '.join(files) if files else 'none'}")
        return {
            "frontend_handoff": frontend_handoff.model_dump_json(indent=2),
            "frontend_research": frontend_research,
            "frontend_summary": summary,
            "frontend_files": files,
        }

    def synthesizer_node(state: MultiAgentState) -> MultiAgentState:
        log_step("[synthesizer] preparing final handoff")
        prompt = f"""
Original request:
{state['request']}

Consulting report:
{state['consulting_report']}

Frontend handoff:
{state.get('frontend_handoff', '')}

Frontend implementation summary:
{state['frontend_summary']}

Created frontend files:
{json.dumps(state.get('frontend_files', []), indent=2)}

Write a short final handoff with these sections:
1. What the consulting specialist delivered
2. What the frontend specialist built
3. Why the frontend task was intentionally separated from the report structure
4. Recommended next steps
""".strip()

        final = models.report.invoke(
            [
                SystemMessage(content=SYNTHESIZER_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )

        log_step("[synthesizer] final handoff ready")
        return {"final_answer": _text(final.content)}

    functions = {
        "lead_agent_node": lead_agent_node,
        "consulting_specialist_node": consulting_specialist_node,
        "frontend_specialist_node": frontend_specialist_node,
        "synthesizer_node": synthesizer_node,
    }
    return _compile(wiring, functions)


def _compile(wiring: code_input.Wiring, functions: dict[str, Callable]):
    def ref(name: str) -> str:
        return START if name == code_input.START else END if name == code_input.END else name

    multi_agent_graph = StateGraph(MultiAgentState)
    for name, fn in wiring.nodes.items():
        multi_agent_graph.add_node(name, functions[fn])
    for a, b in wiring.edges:
        multi_agent_graph.add_edge(ref(a), ref(b))
    for src, _router, mapping in wiring.conditionals:
        path_map = {ref(k): ref(v) for k, v in mapping.items()} if mapping else None
        multi_agent_graph.add_conditional_edges(ref(src), route_after_lead, path_map)
    return multi_agent_graph.compile(checkpointer=MemorySaver())


def reference_wiring() -> code_input.Wiring:
    return code_input.parse_graph_wiring(REFERENCE_WIRING, NODE_FUNCTIONS, ROUTERS).value


def compile_error(wiring: code_input.Wiring) -> str | None:
    """Ask LangGraph to compile the wiring (with placeholder nodes, no model involved). Returns its error, if any."""
    try:
        _compile(wiring, {fn: (lambda state: {}) for fns in NODE_FUNCTIONS.values() for fn in fns})
    except ValueError as e:
        return str(e)
    return None


def wiring_gaps(wiring: code_input.Wiring) -> list[str]:
    """
    What is still missing compared with the notebook's graph. LangGraph compiles a graph with
    unreachable nodes without complaint, so this check is the lab's, not LangGraph's.
    """
    ref, gaps = reference_wiring(), []
    missing_nodes = [n for n in ref.nodes if n not in wiring.nodes]
    if missing_nodes:
        gaps.append("These `add_node` lines are missing: " + ", ".join(f'`"{n}"`' for n in missing_nodes) + ".")
    if (code_input.START, "lead") not in wiring.edges:
        gaps.append('Nothing leads from `START` to `"lead"`, so the lead agent never runs.')
    lead_conditionals = [(router, mapping) for src, router, mapping in wiring.conditionals if src == "lead"]
    if not lead_conditionals:
        gaps.append('There is no conditional edge after `"lead"`. Without `route_after_lead` the lead agent cannot '
                    "choose between answering directly and delegating.")
    else:
        _router, mapping = lead_conditionals[0]
        if mapping is not None:
            if mapping.get("consulting_specialist") != "consulting_specialist":
                gaps.append('`route_after_lead` returns `"consulting_specialist"` for complex requests. '
                            'The path map must send that to the `"consulting_specialist"` node.')
            if mapping.get(code_input.END) != code_input.END:
                gaps.append("`route_after_lead` returns `END` when the lead agent has answered directly. "
                            "The path map needs `END: END`.")
    for a, b in ref.edges:
        if a != code_input.START and (a, b) not in wiring.edges:
            shown = "END" if b == code_input.END else f'"{b}"'
            gaps.append(f'The edge `"{a}"` → `{shown}` is missing.')
    extra = [(a, b) for a, b in wiring.edges if (a, b) not in ref.edges]
    extra += [(src, "…") for src, _r, _m in wiring.conditionals if src != "lead"]
    if extra:
        gaps.append("There are edges the notebook's graph does not have: "
                    + ", ".join(f"`{'START' if a == code_input.START else a} → {'END' if b == code_input.END else b}`"
                                for a, b in extra) + ".")
    return gaps


def run_multi_agent(models: Models, ctx: RunContext, wiring: code_input.Wiring, prompt: str,
                    on_node=None, thread_id: str = "multi-agent-hands-on") -> dict[str, Any]:
    """
    The notebook's `run_multi_agent_with_stream`: stream the graph node by node, then read the final state.
    A failure inside a node is reported in `error`; whatever the earlier nodes produced is still returned.
    """
    app = build_multi_agent_app(models, ctx, wiring)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MULTI_RECURSION_LIMIT}
    path: list[str] = []
    result: dict[str, Any] = {"kind": "multi", "prompt": prompt, "path": path, "error": None}
    used_before, started = ctx.budget.used, time.time()

    ctx.log_step("[run] starting graph stream")
    try:
        for event in app.stream(
            {"messages": [HumanMessage(content=prompt)], "request": prompt},
            config=config,
            stream_mode="updates",
        ):
            for node_name in event:
                path.append(node_name)
                if on_node:
                    on_node(node_name)
        ctx.log_step("[run] graph complete")
    except llm.BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001 - keep the partial state inspectable
        result["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        ctx.log_step(f"[run] stopped: {type(e).__name__}")

    state = dict(app.get_state(config).values)
    state.pop("messages", None)
    result["state"] = state
    result["files"] = dict(ctx.files.files)
    result["frontend_prompt"] = ctx.trace.get("frontend_prompt", "")
    result["frontend_messages"] = ctx.trace.get("frontend_messages", [])
    return _measure(result, ctx, used_before, started)


# ---------------------------------------------------------------- showing the result
def inline_preview(files: dict[str, str]) -> str | None:
    """
    One self-contained HTML document from the generated files: the CSS and JS files are inlined so the
    page can be shown in a sandboxed iframe. (The notebook does the same with f"<style>{css}</style>{html}<script>{js}</script>".)
    """
    html = files.get("index.html")
    if html is None:
        return None
    for name, content in files.items():
        base = re.escape(name.split("/")[-1])
        if name.endswith(".css"):
            tag = f"<style>\n{content}\n</style>"
            html, n = re.subn(rf"<link\b[^>]*href=[\"'][^\"']*{base}[\"'][^>]*>", lambda _m: tag, html, flags=re.I)
            if not n:
                html = _insert_before(html, "</head>", tag)
        elif name.endswith(".js"):
            tag = "<script>\n" + content.replace("</script", "<\\/script") + "\n</script>"
            # Always at the end of <body>: an inline script has no `defer`, so it must run after the markup.
            html = re.sub(rf"<script\b[^>]*src=[\"'][^\"']*{base}[\"'][^>]*>\s*</script>", "", html, flags=re.I)
            html = _insert_before(html, "</body>", tag)
    return html


def _insert_before(html: str, marker: str, addition: str) -> str:
    index = html.lower().rfind(marker)
    return html + addition if index == -1 else html[:index] + addition + html[index:]


# Nothing in the preview may load from or send to the network: inline styles and scripts only.
_PREVIEW_CSP = ('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; '
                'script-src \'unsafe-inline\'; img-src data:; font-src data:; form-action \'none\'; base-uri \'none\'">')


def sandboxed_preview(document: str) -> str:
    """
    Wrap the model-written page for display. The page goes into an inner iframe with
    `sandbox="allow-scripts"` (no `allow-same-origin`), so its JavaScript runs in an isolated origin
    and cannot reach the lab app around it, and a Content-Security-Policy blocks all network access.
    """
    document, n = re.subn(r"(<head\b[^>]*>)", lambda m: m.group(1) + _PREVIEW_CSP, document, count=1, flags=re.I)
    if not n:
        document = _PREVIEW_CSP + document
    return ('<!doctype html><html><body style="margin:0">'
            f'<iframe sandbox="allow-scripts" srcdoc="{html_lib.escape(document, quote=True)}" '
            'style="border:0;width:100%;height:100vh;display:block" title="Generated landing page"></iframe>'
            "</body></html>")
