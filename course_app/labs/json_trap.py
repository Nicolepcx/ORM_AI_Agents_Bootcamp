"""
Day 2 · Session 1b: structured specs, the JSON trap and validated LangGraph handoffs.

Adapted from DAY_2_HANDS_ON_SESSION_1_structured_spec_langgraph.ipynb. The models, validators,
prompts, messy inputs and the graph are the notebook's. What differs:

  - The chat model is passed in (created per browser session by the page) instead of a global `llm`.
  - `node_validate_workflow` takes the contract it validates against as an argument, so the last
    step of the lab can swap in a `WorkflowSpec` edited by the attendee.
  - The forced handoff failure follows the graph's own routing (validate -> validation_fail)
    instead of calling the emit node by hand.
"""

import json
import re
from typing import Any, Literal, Self, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)

from core import code_input

MAX_MESSAGE_CHARS = 1200
MAX_JSON_CHARS = 6000
RECURSION_LIMIT = 8          # the longest path through the graph is 4 nodes

# ---------------------------------------------------------------- 1) WorkflowSpec
_SLUG = re.compile(r'^[a-z][a-z0-9_]{1,63}$')


class EscalationTrigger(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    condition: str = Field(
        min_length=4,
        max_length=240,
        description="When to escalate (natural language, one clause).",
    )
    target_team: Literal["legal", "security", "support", "management", "other"] = Field(
        description="Who receives the escalation."
    )
    severity: Literal["low", "medium", "high"] = "medium"


class ToolNeed(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(description="Machine-friendly tool or integration id.")
    purpose: str = Field(min_length=8, max_length=400)
    required: bool = True

    @field_validator("name", mode="after")
    @classmethod
    def slug_name(cls, v: str) -> str:
        raw = v.strip().lower().replace(" ", "_").replace("-", "_")
        if not _SLUG.match(raw):
            raise ValueError(f"tool name must match {_SLUG.pattern}, got {v!r}")
        return raw


class WorkflowSpec(BaseModel):
    '''Contract for building router + tool nodes + HITL in LangGraph (or similar).'''

    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    system_goal: str = Field(min_length=8, max_length=500)
    capabilities: list[str] = Field(
        min_length=1,
        max_length=16,
        description="What the assistant is allowed to do end-to-end.",
    )
    restricted_actions: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Actions or topics the assistant must refuse or block.",
    )
    escalation_triggers: list[EscalationTrigger] = Field(default_factory=list, max_length=12)
    required_tools: list[ToolNeed] = Field(default_factory=list, max_length=16)
    human_in_loop: bool = Field(description="True if humans must approve or take over some paths.")
    open_questions: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("capabilities", mode="after")
    @classmethod
    def strip_capabilities(cls, v: list[str]) -> list[str]:
        out = [s.strip() for s in v if s and str(s).strip()]
        if not out:
            raise ValueError("capabilities must contain at least one non-empty string")
        return out

    @field_validator("restricted_actions", mode="after")
    @classmethod
    def strip_restricted(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and str(s).strip()]

    @model_validator(mode="after")
    def escalations_require_hitl(self) -> Self:
        if self.escalation_triggers and not self.human_in_loop:
            raise ValueError("escalation_triggers is non-empty but human_in_loop is False")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def escalation_count(self) -> int:
        return len(self.escalation_triggers)


# ---------------------------------------------------------------- 2) CodingScaffold
class ProcessingStep(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    step_id: str = Field(description="snake_case id, e.g. read_csv")
    description: str = Field(min_length=6, max_length=300)

    @field_validator("step_id", mode="after")
    @classmethod
    def slug_step(cls, v: str) -> str:
        raw = v.strip().lower().replace(" ", "_").replace("-", "_")
        if not _SLUG.match(raw):
            raise ValueError(f"step_id must match slug pattern, got {v!r}")
        return raw


class CodingScaffold(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    language: Literal["python", "typescript", "go", "other"] = "python"
    input_type: str = Field(min_length=2, max_length=120)
    processing_steps: list[ProcessingStep] = Field(min_length=1, max_length=24)
    output_type: str = Field(min_length=2, max_length=120)
    dependencies: list[str] = Field(default_factory=list, max_length=32)
    edge_cases: list[str] = Field(default_factory=list, max_length=24)
    open_questions: list[str] = Field(default_factory=list, max_length=20)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def suggested_entrypoint(self) -> str:
        lang = self.language
        if lang == "python":
            return "main.py::main"
        if lang == "typescript":
            return "src/index.ts::main"
        return "README + single entry script"

    @model_validator(mode="after")
    def steps_order_unique(self) -> Self:
        ids = [s.step_id for s in self.processing_steps]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate step_id in processing_steps: {ids}")
        return self


# ---------------------------------------------------------------- 3) the JSON trap
# JSON that loads but violates a cross-field rule: escalations without humans in the loop.
BAD_PAYLOAD = {
    "system_goal": "assistant",
    "capabilities": ["answer policy questions"],
    "human_in_loop": False,
    "escalation_triggers": [
        {"condition": "legal risk", "target_team": "legal", "severity": "high"}
    ],
}
BAD_JSON = json.dumps(BAD_PAYLOAD, indent=2)
FIXED_JSON = json.dumps({**BAD_PAYLOAD, "human_in_loop": True}, indent=2)

# Union adapter: validate discriminated payloads from an API queue
WorkflowOrScaffold = TypeAdapter(WorkflowSpec | CodingScaffold)

# Wrong model for the payload → ValidationError even if JSON is fine
SCAFFOLD_LIKE = {
    "language": "python",
    "input_type": "csv",
    "processing_steps": [{"step_id": "read", "description": "read file"}],
    "output_type": "report",
}


def check_payload(text: str, contract: type[BaseModel] = WorkflowSpec) -> dict[str, Any]:
    """The trap in two lines: `json.loads` checks syntax, `model_validate_json` checks the contract."""
    result: dict[str, Any] = {"json_ok": False, "json_error": None, "valid": False, "error": None, "obj": None}
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        result["json_error"] = str(e)
        return result
    result["json_ok"] = True
    try:
        result["obj"] = contract.model_validate_json(text)
        result["valid"] = True
    except ValidationError as e:
        result["error"] = str(e)
    return result


def wrong_model_demo(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate one dict against the wrong top-level model, then against the union of both contracts."""
    out: dict[str, Any] = {"workflow_error": None, "union_type": None, "union_error": None, "entrypoint": None}
    try:
        WorkflowSpec.model_validate(payload)
    except ValidationError as e:
        out["workflow_error"] = str(e)
    try:
        ok = WorkflowOrScaffold.validate_python(payload)
        out["union_type"] = type(ok).__name__
        out["entrypoint"] = getattr(ok, "suggested_entrypoint", None)
    except ValidationError as e:
        out["union_error"] = str(e)
    return out


# ---------------------------------------------------------------- 4) extraction
WORKFLOW_EXTRACT_SYSTEM = """You extract a WorkflowSpec from messy stakeholder text.

Rules:
- capabilities: concrete verbs (policy_qa, document_summary, ticket_creation, ...).
- restricted_actions: things the bot must NOT do.
- escalation_triggers: each needs condition + target_team + severity.
- required_tools: integrations (vector_db, slack_post, crm_lookup) with purpose.
- human_in_loop must be true if any human escalation or approval is described.
- open_questions: unknowns; do not invent org details.
"""

SCAFFOLD_EXTRACT_SYSTEM = """You extract a CodingScaffold from a messy coding request.

Rules:
- processing_steps: ordered pipeline; step_id is snake_case; description is actionable.
- dependencies: packages or services if implied else empty.
- edge_cases: data quality, scale, failure modes mentioned or clearly implied.
- open_questions: ambiguities only.
"""

MESSY_WORKFLOW = (
    "We need an internal assistant that can answer policy questions, summarize uploaded documents, "
    "and escalate anything risky to legal. It should never execute financial transactions or send "
    "external email without a human approving first."
)

MESSY_SCAFFOLD = (
    "Can you make a small Python script that reads a CSV of orders, filters failed payments, "
    "dedupes by customer id, and writes a summary markdown report? Dates might be messy."
)


def extract_workflow_spec(llm, text: str) -> WorkflowSpec:
    chain = llm.with_structured_output(WorkflowSpec)
    return chain.invoke(
        [SystemMessage(content=WORKFLOW_EXTRACT_SYSTEM), HumanMessage(content=text[:MAX_MESSAGE_CHARS])]
    )


def extract_coding_scaffold(llm, text: str) -> CodingScaffold:
    chain = llm.with_structured_output(CodingScaffold)
    return chain.invoke(
        [SystemMessage(content=SCAFFOLD_EXTRACT_SYSTEM), HumanMessage(content=text[:MAX_MESSAGE_CHARS])]
    )


# ---------------------------------------------------------------- 5) LangGraph
class RequestKind(BaseModel):
    kind: Literal["workflow", "coding"] = Field(
        description="workflow = agent/policy assistant spec; coding = script or service scaffold"
    )
    confidence: Literal["high", "medium", "low"] = "high"
    rationale: str = Field(max_length=200, default="")


class GraphState(TypedDict, total=False):
    user_message: str
    kind: str
    draft_json: str
    validated_workflow: dict[str, Any] | None
    validated_scaffold: dict[str, Any] | None
    last_error: str | None
    artifact: str
    trace: list[str]


def append_trace(state: GraphState, msg: str) -> list[str]:
    return [*state.get("trace", []), msg]


ROUTER_SYSTEM = '''Classify the user message as:
- workflow: building an assistant/agent with policies, tools, escalation, humans in the loop
- coding: building a script, CLI, ETL, report, or service scaffold

Return kind + brief rationale.'''


def route_by_kind(state: GraphState) -> str:
    return state.get("kind") or "workflow"


def node_validate_workflow(state: GraphState, contract: type[BaseModel] = WorkflowSpec) -> GraphState:
    try:
        obj = contract.model_validate_json(state["draft_json"])
    except ValidationError as e:
        return {
            "validated_workflow": None,
            "last_error": str(e),
            "trace": append_trace(state, "validate_workflow FAILED"),
        }
    return {
        "validated_workflow": obj.model_dump(mode="json"),
        "last_error": None,
        "trace": append_trace(state, "validate_workflow OK"),
    }


def node_validate_scaffold(state: GraphState) -> GraphState:
    try:
        obj = CodingScaffold.model_validate_json(state["draft_json"])
    except ValidationError as e:
        return {
            "validated_scaffold": None,
            "last_error": str(e),
            "trace": append_trace(state, "validate_scaffold FAILED"),
        }
    return {
        "validated_scaffold": obj.model_dump(mode="json"),
        "last_error": None,
        "trace": append_trace(state, "validate_scaffold OK"),
    }


def workflow_to_artifact(d: dict[str, Any]) -> str:
    lines = [
        "## Agent workflow brief",
        f"**Goal:** {d.get('system_goal', 'n/a')}",
        f"**HITL:** {d.get('human_in_loop', 'n/a')}",
        "",
        "### Capabilities",
        *[f"- {c}" for c in d.get("capabilities") or []],
        "",
        "### Restricted",
        *[f"- {x}" for x in d.get("restricted_actions") or []],
        "",
        "### Escalations",
        *[f"- {e['condition']} → {e['target_team']} ({e['severity']})" for e in d.get("escalation_triggers") or []],
        "",
        "### Tools",
        *[f"- {t['name']}: {t['purpose']}" for t in d.get("required_tools") or []],
    ]
    if d.get("open_questions"):
        lines += ["", "### Open questions", *[f"- {q}" for q in d["open_questions"]]]
    return "\n".join(lines)


def scaffold_to_artifact(d: dict[str, Any]) -> str:
    lines = [
        "## Coding scaffold",
        f"**Language:** {d['language']}",
        f"**Suggested entry:** {d.get('suggested_entrypoint', 'n/a')}",
        f"**Input:** {d['input_type']} → **Output:** {d['output_type']}",
        "",
        "### Steps",
    ]
    for i, s in enumerate(d["processing_steps"], 1):
        lines.append(f"{i}. `{s['step_id']}` — {s['description']}")
    if d.get("dependencies"):
        lines += ["", "### Dependencies", *[f"- {p}" for p in d["dependencies"]]]
    if d.get("edge_cases"):
        lines += ["", "### Edge cases", *[f"- {e}" for e in d["edge_cases"]]]
    if d.get("open_questions"):
        lines += ["", "### Open questions", *[f"- {q}" for q in d["open_questions"]]]
    return "\n".join(lines)


def node_emit_workflow(state: GraphState) -> GraphState:
    d = state.get("validated_workflow")
    art = workflow_to_artifact(d) if d else f"ERROR: {state.get('last_error')}"
    return {"artifact": art, "trace": append_trace(state, "emit_workflow")}


def node_emit_scaffold(state: GraphState) -> GraphState:
    d = state.get("validated_scaffold")
    art = scaffold_to_artifact(d) if d else f"ERROR: {state.get('last_error')}"
    return {"artifact": art, "trace": append_trace(state, "emit_scaffold")}


def node_validation_fail(state: GraphState) -> GraphState:
    msg = state.get("last_error") or "unknown validation error"
    return {
        "artifact": f"## Validation failed at handoff\n\n```\n{msg}\n```",
        "trace": append_trace(state, "validation_fail"),
    }


def route_after_validate_workflow(state: GraphState) -> str:
    return "ok" if state.get("validated_workflow") else "fail"


def route_after_validate_scaffold(state: GraphState) -> str:
    return "ok" if state.get("validated_scaffold") else "fail"


# The wiring exactly as in the notebook's `build_app`. The lab draws the graph from these lines
# and builds the real graph from them too.
GRAPH_WIRING = '''\
g.add_node("classify", node_classify)
g.add_node("extract_workflow", node_extract_workflow)
g.add_node("extract_scaffold", node_extract_scaffold)
g.add_node("validate_workflow", node_validate_workflow)
g.add_node("validate_scaffold", node_validate_scaffold)
g.add_node("emit_workflow", node_emit_workflow)
g.add_node("emit_scaffold", node_emit_scaffold)
g.add_node("validation_fail", node_validation_fail)

g.add_edge(START, "classify")
g.add_conditional_edges(
    "classify",
    route_by_kind,
    {"workflow": "extract_workflow", "coding": "extract_scaffold"},
)
g.add_edge("extract_workflow", "validate_workflow")
g.add_edge("extract_scaffold", "validate_scaffold")
g.add_conditional_edges(
    "validate_workflow",
    route_after_validate_workflow,
    {"ok": "emit_workflow", "fail": "validation_fail"},
)
g.add_conditional_edges(
    "validate_scaffold",
    route_after_validate_scaffold,
    {"ok": "emit_scaffold", "fail": "validation_fail"},
)
g.add_edge("emit_workflow", END)
g.add_edge("emit_scaffold", END)
g.add_edge("validation_fail", END)
'''

NODE_NAMES = ["classify", "extract_workflow", "extract_scaffold", "validate_workflow", "validate_scaffold",
              "emit_workflow", "emit_scaffold", "validation_fail"]
ROUTERS = {
    "route_by_kind": route_by_kind,
    "route_after_validate_workflow": route_after_validate_workflow,
    "route_after_validate_scaffold": route_after_validate_scaffold,
}


def graph_wiring() -> code_input.Wiring:
    return code_input.parse_graph_wiring(GRAPH_WIRING, {n: [f"node_{n}"] for n in NODE_NAMES}, list(ROUTERS)).value


def build_app(llm, workflow_contract: type[BaseModel] = WorkflowSpec):
    """
    classify -> extract -> validate handoff -> emit / validation_fail.
    The three nodes that call the model are defined here because they need `llm`.
    """

    def node_classify(state: GraphState) -> GraphState:
        chain = llm.with_structured_output(RequestKind)
        rk = chain.invoke(
            [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=state["user_message"][:MAX_MESSAGE_CHARS])]
        )
        return {
            "kind": rk.kind,
            "trace": append_trace(state, f"classify -> {rk.kind} ({rk.confidence})"),
        }

    def node_extract_workflow(state: GraphState) -> GraphState:
        spec = extract_workflow_spec(llm, state["user_message"])
        # Simulate wire handoff: only JSON crosses the boundary
        raw = spec.model_dump_json()
        return {
            "draft_json": raw,
            "trace": append_trace(state, "extract_workflow -> draft_json set"),
        }

    def node_extract_scaffold(state: GraphState) -> GraphState:
        spec = extract_coding_scaffold(llm, state["user_message"])
        raw = spec.model_dump_json()
        return {
            "draft_json": raw,
            "trace": append_trace(state, "extract_scaffold -> draft_json set"),
        }

    functions = {
        "node_classify": node_classify,
        "node_extract_workflow": node_extract_workflow,
        "node_extract_scaffold": node_extract_scaffold,
        "node_validate_workflow": lambda state: node_validate_workflow(state, workflow_contract),
        "node_validate_scaffold": node_validate_scaffold,
        "node_emit_workflow": node_emit_workflow,
        "node_emit_scaffold": node_emit_scaffold,
        "node_validation_fail": node_validation_fail,
    }
    wiring = graph_wiring()
    g = StateGraph(GraphState)
    for name, fn in wiring.nodes.items():
        g.add_node(name, functions[fn])
    for a, b in wiring.edges:
        g.add_edge(START if a == code_input.START else a, END if b == code_input.END else b)
    for src, router, mapping in wiring.conditionals:
        g.add_conditional_edges(src, ROUTERS[router], mapping)
    return g.compile()


def run_graph(app, message: str, on_step=None) -> dict[str, Any]:
    """
    One run, streamed node by node so the path is visible.
    Returns {"state": final state, "visited": [node names in order]}.
    """
    state: dict[str, Any] = {"user_message": message, "trace": []}
    visited: list[str] = []
    for update in app.stream(dict(state), config={"recursion_limit": RECURSION_LIMIT}, stream_mode="updates"):
        for node, payload in update.items():
            visited.append(node)
            state.update(payload or {})
            if on_step:
                on_step(len(visited), node, (state.get("trace") or [""])[-1])
    return {"state": state, "visited": visited}


# ---------------------------------------------------------------- 6) corrupt the handoff
def corrupt_step_id(draft_json: str, new_step_id: str) -> tuple[str, str]:
    """
    Nested corruption: mimics a UI / export / microservice "helpfully" rewriting one label.
    Returns (corrupted JSON, the original step_id).
    """
    parsed = json.loads(draft_json)
    steps = parsed.get("processing_steps") or []
    if not steps:
        raise RuntimeError("Expected processing_steps from extraction; run the coding message through the graph again.")
    original = steps[0]["step_id"]
    parsed["processing_steps"][0]["step_id"] = new_step_id
    return json.dumps(parsed), original


def handoff(draft_json: str, kind: Literal["workflow", "coding"], workflow_contract: type[BaseModel] = WorkflowSpec,
            trace: list[str] | None = None) -> dict[str, Any]:
    """
    The second half of the graph for a `draft_json` that is already on the wire:
    validate -> route -> emit or validation_fail. Same node functions and routers, no model call.
    """
    state: dict[str, Any] = {"kind": kind, "draft_json": draft_json, "trace": list(trace or [])}
    if kind == "workflow":
        visited = ["validate_workflow"]
        state.update(node_validate_workflow(state, workflow_contract))
        ok = route_after_validate_workflow(state) == "ok"
        visited.append("emit_workflow" if ok else "validation_fail")
        state.update(node_emit_workflow(state) if ok else node_validation_fail(state))
    else:
        visited = ["validate_scaffold"]
        state.update(node_validate_scaffold(state))
        ok = route_after_validate_scaffold(state) == "ok"
        visited.append("emit_scaffold" if ok else "validation_fail")
        state.update(node_emit_scaffold(state) if ok else node_validation_fail(state))
    return {"state": state, "visited": visited}


# ---------------------------------------------------------------- 7) the contract, editable
# `WorkflowSpec` as text for the class editor. The computed field `escalation_count` is left out:
# the editor reads field definitions only.
EDITABLE_WORKFLOW = '''\
class WorkflowSpec(BaseModel):
    system_goal: str = Field(min_length=8, max_length=500)
    capabilities: list[str] = Field(
        min_length=1,
        max_length=16,
        description="What the assistant is allowed to do end-to-end.",
    )
    restricted_actions: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Actions or topics the assistant must refuse or block.",
    )
    escalation_triggers: list[EscalationTrigger] = Field(default_factory=list, max_length=12)
    required_tools: list[ToolNeed] = Field(default_factory=list, max_length=16)
    human_in_loop: bool = Field(description="True if humans must approve or take over some paths.")
    open_questions: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("capabilities", mode="after")
    @classmethod
    def strip_capabilities(cls, v: list[str]) -> list[str]:
        out = [s.strip() for s in v if s and str(s).strip()]
        if not out:
            raise ValueError("capabilities must contain at least one non-empty string")
        return out

    @field_validator("restricted_actions", mode="after")
    @classmethod
    def strip_restricted(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and str(s).strip()]

    @model_validator(mode="after")
    def escalations_require_hitl(self) -> Self:
        if self.escalation_triggers and not self.human_in_loop:
            raise ValueError("escalation_triggers is non-empty but human_in_loop is False")
        return self
'''

# The same class without the cross-field rule: the solution of the last experiment.
EDITABLE_WORKFLOW_NO_INVARIANT = EDITABLE_WORKFLOW.split("    @model_validator")[0].rstrip() + "\n"

EDITOR_TYPES = {"EscalationTrigger": EscalationTrigger, "ToolNeed": ToolNeed}
EDITOR_CONFIG = ConfigDict(str_strip_whitespace=True, validate_assignment=True)


def _strip_capabilities(cls, v: list[str]) -> list[str]:
    out = [s.strip() for s in v if s and str(s).strip()]
    if not out:
        raise ValueError("capabilities must contain at least one non-empty string")
    return out


def _strip_restricted(cls, v: list[str]) -> list[str]:
    return [s.strip() for s in v if s and str(s).strip()]


def _escalations_require_hitl(self):
    if getattr(self, "escalation_triggers", None) and not getattr(self, "human_in_loop", False):
        raise ValueError("escalation_triggers is non-empty but human_in_loop is False")
    return self


def workflow_validators() -> dict[str, Any]:
    """
    Validators the class editor may refer to *by name*. The method body typed in the editor is never
    run: keeping `def escalations_require_hitl` attaches this implementation, deleting it switches
    the rule off.
    """
    return {
        "strip_capabilities": field_validator("capabilities", mode="after", check_fields=False)(
            classmethod(_strip_capabilities)),
        "strip_restricted": field_validator("restricted_actions", mode="after", check_fields=False)(
            classmethod(_strip_restricted)),
        "escalations_require_hitl": model_validator(mode="after")(_escalations_require_hitl),
    }


def parse_contract(text: str) -> code_input.Parsed:
    """Build the edited `WorkflowSpec` from the editor text (field definitions only, nothing is executed)."""
    parsed = code_input.parse_model_classes(text, validators=workflow_validators, extra_types=EDITOR_TYPES,
                                            config=EDITOR_CONFIG)
    if parsed.ok and "WorkflowSpec" not in parsed.value:
        return code_input.Parsed(error="Keep the class name `WorkflowSpec`: the graph validates against it.")
    return parsed
