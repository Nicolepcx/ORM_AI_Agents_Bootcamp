"""
Day 2 · Session 1a: from stakeholder chaos to structure.

Adapted from DAY_2_HANDS_ON_SESSION_1_stakeholder_chaos_to_structure.ipynb. Schema, config,
prompt, requests and formatters are the notebook's. Two things differ, because in the lab the
schema itself can be edited:

  - `CONFIG` and the schema are passed in as arguments instead of being module globals
    (one copy per browser session).
  - The prompt and the formatters only use the fields the schema really has. A field that is
    gone shows up as "not captured by this schema" instead of raising AttributeError.
"""

import json
import re
import typing
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

NOT_CAPTURED = "not captured by this schema"
MAX_REQUEST_CHARS = 1200


def _snake_token(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_") or "item"


# ---------------------------------------------------------------- the weak starting point
class BadSpec(BaseModel):
    request: str
    details: list[str]


# ---------------------------------------------------------------- the reference schema
class TaskSpec(BaseModel):
    """Contract for turning messy stakeholder text into tool-ready structure.

    Field → downstream use:
    - task_type / priority → triage, boards, routing
    - objective → issue title, README one-liner
    - must_have / nice_to_have → acceptance criteria, milestones
    - exclusions → safety / policy checks, router negatives
    - constraints → NFR checklist, test plan
    - output_format → codegen package layout, export pipeline
    - human_handoff → HITL nodes, escalation rules
    - open_questions → sub-tasks or discovery tickets
    """

    task_type: Literal["dashboard", "chatbot", "script"] = Field(
        description="Primary bucket: analytics UI, conversational assistant, or batch/automation script."
    )
    objective: str = Field(
        description="One sentence outcome in plain language; suitable as an issue title body line."
    )
    priority: Literal["high", "medium", "low"] = Field(
        description="Inferred urgency; use medium when not stated.",
    )
    must_have: list[str] = Field(
        default_factory=list,
        description="Firm requirements or clearly in-scope capabilities (snake_case tokens).",
    )
    nice_to_have: list[str] = Field(
        default_factory=list,
        description="Optional, later, or hedged items (maybe, probably, later) as snake_case tokens.",
    )
    exclusions: list[str] = Field(
        default_factory=list,
        description="Explicit out-of-scope topics or behaviors to refuse / escalate (snake_case).",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Non-functional constraints: simple UX, latency, privacy, platforms (snake_case).",
    )
    output_format: str | None = Field(
        default=None,
        description="Stated deliverable medium: pdf_export, cleaned_csv, slack_bot, etc.",
    )
    human_handoff: bool = Field(
        default=False,
        description="True if a human must handle some cases or approvals.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Unresolved ambiguities; short interrogative phrases, not guesses.",
    )

    @field_validator(
        "must_have",
        "nice_to_have",
        "exclusions",
        "constraints",
        mode="before",
    )
    @classmethod
    def _normalize_tokens(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        return [_snake_token(str(x)) for x in v]


# The same class as text: what the schema editor starts from, and what "Reset" restores.
REFERENCE_SCHEMA = '''\
class TaskSpec(BaseModel):
    task_type: Literal["dashboard", "chatbot", "script"] = Field(
        description="Primary bucket: analytics UI, conversational assistant, or batch/automation script."
    )
    objective: str = Field(
        description="One sentence outcome in plain language; suitable as an issue title body line."
    )
    priority: Literal["high", "medium", "low"] = Field(
        description="Inferred urgency; use medium when not stated.",
    )
    must_have: list[str] = Field(
        default_factory=list,
        description="Firm requirements or clearly in-scope capabilities (snake_case tokens).",
    )
    nice_to_have: list[str] = Field(
        default_factory=list,
        description="Optional, later, or hedged items (maybe, probably, later) as snake_case tokens.",
    )
    exclusions: list[str] = Field(
        default_factory=list,
        description="Explicit out-of-scope topics or behaviors to refuse / escalate (snake_case).",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Non-functional constraints: simple UX, latency, privacy, platforms (snake_case).",
    )
    output_format: str | None = Field(
        default=None,
        description="Stated deliverable medium: pdf_export, cleaned_csv, slack_bot, etc.",
    )
    human_handoff: bool = Field(
        default=False,
        description="True if a human must handle some cases or approvals.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Unresolved ambiguities; short interrogative phrases, not guesses.",
    )

    @field_validator("must_have", "nice_to_have", "exclusions", "constraints", mode="before")
    @classmethod
    def _normalize_tokens(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        return [_snake_token(str(x)) for x in v]
'''

# The suggested experiment: the warm-up's weak shape. Everything lands in one list.
WEAK_SCHEMA = '''\
class TaskSpec(BaseModel):
    task_type: Literal["dashboard", "chatbot", "script"]
    details: list[str]
'''

TOKEN_FIELDS = ("must_have", "nice_to_have", "exclusions", "constraints")


def _normalize_tokens(cls, v: Any) -> Any:
    if not isinstance(v, list):
        return v
    return [_snake_token(str(x)) for x in v]


def editor_validators() -> dict[str, Any]:
    """
    Validators the schema editor may refer to *by name*. The method body typed in the editor is
    never run: keeping `def _normalize_tokens` attaches this implementation, deleting it switches
    the validator off. `check_fields=False` lets it apply to whichever token fields still exist.
    """
    return {
        "_normalize_tokens": field_validator(*TOKEN_FIELDS, mode="before", check_fields=False)(
            classmethod(_normalize_tokens)
        ),
    }


def pick_schema(models: dict[str, type[BaseModel]]) -> type[BaseModel]:
    """The class the extraction uses: `TaskSpec` if it is still called that, otherwise the last one defined."""
    return models.get("TaskSpec") or list(models.values())[-1]


# ---------------------------------------------------------------- configuration + validation
DEFAULT_CONFIG: dict[str, Any] = {
    "allow_inference": False,
    "collect_open_questions": True,
    "require_must_have": True,
}


def has(spec_or_schema: Any, name: str) -> bool:
    cls = spec_or_schema if isinstance(spec_or_schema, type) else type(spec_or_schema)
    return name in cls.model_fields


def validate_task_spec(spec: BaseModel, config: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if config.get("require_must_have"):
        if not has(spec, "must_have"):
            issues.append("require_must_have is True but this schema has no must_have field.")
        elif not spec.must_have:
            issues.append("must_have is empty but require_must_have is True.")
    if (has(spec, "human_handoff") and has(spec, "exclusions") and has(spec, "task_type")
            and spec.human_handoff and not spec.exclusions and spec.task_type == "chatbot"):
        issues.append(
            "human_handoff is True for a chatbot but exclusions is empty — verify escalation triggers are captured."
        )
    return issues


# ---------------------------------------------------------------- system prompt
def _options(schema: type[BaseModel], name: str, fallback: str) -> str:
    """`a | b | c` from a Literal field, so the prompt follows the schema if you extend the Literal."""
    annotation = schema.model_fields[name].annotation
    if typing.get_origin(annotation) is Literal:
        return " | ".join(str(a) for a in typing.get_args(annotation))
    return fallback


def slot_lines(schema: type[BaseModel]) -> list[str]:
    """One prompt line per field the schema has. Known fields use the notebook's wording."""
    known = {
        "task_type": lambda: f"task_type: {_options(schema, 'task_type', 'dashboard | chatbot | script')}",
        "objective": lambda: "objective: one clear sentence",
        "priority": lambda: f"priority: {_options(schema, 'priority', 'high | medium | low')} (default medium if unstated)",
        "must_have": lambda: "must_have: non-negotiable capabilities (snake_case list)",
        "nice_to_have": lambda: 'nice_to_have: optional, "later", "maybe", weakly committed items (snake_case)',
        "exclusions": lambda: "exclusions: topics or request types the user said to refuse or not handle (snake_case)",
        "constraints": lambda: "constraints: non-functional requirements like simplicity, performance, compliance (snake_case)",
        "output_format": lambda: "output_format: concrete deliverable medium if implied (e.g. pdf_export, cleaned_csv); else null",
        "human_handoff": lambda: "human_handoff: true if any scenario must go to a person",
        "open_questions": lambda: "open_questions: what you still need to know; short phrases",
    }
    lines = []
    for name, info in schema.model_fields.items():
        if name in known:
            lines.append(f"- {known[name]()}")
        else:
            lines.append(f"- {name}: {info.description or '(no description in the schema)'}")
    return lines


def build_system_prompt(schema: type[BaseModel], config: dict[str, Any], tighten: bool = False) -> str:
    allow = config.get("allow_inference", True)
    questions = config.get("collect_open_questions", True)
    rules = []
    if has(schema, "must_have"):
        rules.append("Do not invent requirements. If the user did not imply it, it does not belong in must_have.")
    else:
        rules.append("Do not invent requirements.")
    if has(schema, "human_handoff") and has(schema, "exclusions"):
        rules.append("Billing/support/legal handoffs usually imply human_handoff true and exclusions should name the topic area.")
    if has(schema, "nice_to_have") and has(schema, "must_have"):
        rules.append('Hedged language ("maybe", "probably later") → nice_to_have, not must_have.')
    abstain = "do not guess—put unknowns in open_questions" if has(schema, "open_questions") else "do not guess"
    rules.append(f"Inference policy: {'you may infer reasonable unstated engineering details' if allow else abstain}.")
    if has(schema, "open_questions"):
        rules.append(f"Open questions policy: {'list every important unresolved ambiguity' if questions else 'only include blocking unknowns'}.")
        if tighten and has(schema, "task_type"):
            buckets = _options(schema, "task_type", "dashboard | chatbot | script").replace(" | ", "/")
            rules.append(f"Use open_questions if none of {buckets} fits.")
    return (
        f"You extract a {schema.__name__} from a messy stakeholder message.\n\n"
        "Schema slots:\n" + "\n".join(slot_lines(schema)) + "\n\n"
        "Rules:\n" + "\n".join(f"- {r}" for r in rules) + "\n"
    )


# Stretch: vocabulary hints per task_type
TASK_VOCAB: dict[str, dict[str, list[str]]] = {
    "dashboard": {
        "must_have_suggestions": [
            "trends_by_region",
            "trends_by_product_line",
            "pdf_export",
            "sales_metrics",
        ],
    },
    "chatbot": {
        "must_have_suggestions": ["support_docs_grounding", "human_escalation_path"],
        "exclusion_suggestions": ["billing_questions"],
    },
    "script": {
        "must_have_suggestions": [
            "normalize_country_field",
            "normalize_date_formats",
            "batch_csv_processing",
        ],
    },
}


def build_system_prompt_with_vocab(schema: type[BaseModel], config: dict[str, Any], tighten: bool = False) -> str:
    base = build_system_prompt(schema, config, tighten)
    vocab_block = json.dumps(TASK_VOCAB, indent=2)
    return (
        base
        + "\n\nOptional vocabulary hints (prefer these tokens when they fit; still obey user text):\n"
        + vocab_block
    )


# ---------------------------------------------------------------- extraction
def extract_task_spec(chat_model, schema: type[BaseModel], message: str, config: dict[str, Any],
                      vocab: bool = False, tighten: bool = False) -> BaseModel:
    """One model call. `schema` is the reference `TaskSpec` or the class built from the editor."""
    prompt = (build_system_prompt_with_vocab if vocab else build_system_prompt)(schema, config, tighten)
    chain = chat_model.with_structured_output(schema)
    return chain.invoke(
        [SystemMessage(content=prompt), HumanMessage(content=message[:MAX_REQUEST_CHARS])]
    )


# ---------------------------------------------------------------- downstream formatters
# Each function is boring: string formatting only, no second LLM pass.
FORMATTER_FIELDS = ("task_type", "objective", "priority", "must_have", "nice_to_have", "exclusions",
                    "constraints", "output_format", "human_handoff", "open_questions")

DOWNSTREAM_USE = {
    "task_type": "triage, boards, routing",
    "priority": "triage, boards, routing",
    "objective": "issue title, README one-liner",
    "must_have": "acceptance criteria, milestones",
    "nice_to_have": "acceptance criteria, milestones",
    "exclusions": "safety / policy checks, router negatives",
    "constraints": "NFR checklist, test plan",
    "output_format": "codegen package layout, export pipeline",
    "human_handoff": "HITL nodes, escalation rules",
    "open_questions": "sub-tasks or discovery tickets",
}


def _text(spec: BaseModel, name: str) -> str:
    return str(getattr(spec, name)) if has(spec, name) else f"_{NOT_CAPTURED}_"


def _items(spec: BaseModel, name: str) -> list[str]:
    value = getattr(spec, name, None) if has(spec, name) else None
    if value is None:
        return []
    return [str(x) for x in value] if isinstance(value, (list, tuple, set)) else [str(value)]


def _bullets(spec: BaseModel, name: str, fmt: str, empty: list[str]) -> list[str]:
    if not has(spec, name):
        return [f"- _{NOT_CAPTURED}_"]
    return [fmt.format(x) for x in _items(spec, name)] or empty


def task_spec_to_github_issue(spec: BaseModel) -> str:
    title = f"[{_text(spec, 'task_type')}] {_text(spec, 'objective')[:65]}"
    lines = [
        f"## {title}",
        "",
        f"**Priority:** {_text(spec, 'priority')}",
        "",
        "### Objective",
        _text(spec, "objective"),
        "",
        "### Must have",
    ]
    lines += _bullets(spec, "must_have", "- [ ] `{}`", ["- _none extracted_"])
    lines += ["", "### Nice to have"]
    lines += _bullets(spec, "nice_to_have", "- {}", ["- _none_"])
    lines += ["", "### Exclusions / guardrails"]
    lines += _bullets(spec, "exclusions", "- {}", ["- _none_"])
    if not has(spec, "constraints") or spec.constraints:
        lines += ["", "### Constraints"]
        lines += _bullets(spec, "constraints", "- {}", [])
    if not has(spec, "output_format"):
        lines += ["", f"### Output format\n_{NOT_CAPTURED}_"]
    elif spec.output_format:
        lines += ["", f"### Output format\n`{spec.output_format}`"]
    if has(spec, "human_handoff"):
        lines += ["", f"### Human handoff\n{'Yes' if spec.human_handoff else 'No'}"]
    else:
        lines += ["", f"### Human handoff\n_{NOT_CAPTURED}_"]
    if not has(spec, "open_questions") or spec.open_questions:
        lines += ["", "### Open questions"]
        lines += _bullets(spec, "open_questions", "- {}", [])
    return "\n".join(lines)


def task_spec_to_jira_fields(spec: BaseModel) -> dict[str, Any]:
    """Shape similar to Atlassian REST payloads (labels/summary/description only)."""
    summary = f"[{_text(spec, 'task_type')}] {_text(spec, 'objective')[:200]}"
    labels = sorted(
        {str(getattr(spec, f)) for f in ("task_type", "priority") if has(spec, f)}
        | {f"must:{x}" for x in _items(spec, "must_have")[:8]}
        | {f"exclude:{x}" for x in _items(spec, "exclusions")[:8]}
    )
    description = task_spec_to_github_issue(spec)
    return {
        "fields": {
            "summary": summary,
            "description": {"type": "doc", "version": 1, "content": [{"type": "paragraph", "content": [{"type": "text", "text": description[:32000]}]}]},
            "labels": labels[:20],
        }
    }


def task_spec_to_jira_simple(spec: BaseModel) -> dict[str, Any]:
    """Flat JSON for teaching / mock APIs (easier to read than ADF)."""
    return {
        "summary": f"[{_text(spec, 'task_type')}] {_text(spec, 'objective')[:200]}",
        "priority": getattr(spec, "priority") if has(spec, "priority") else NOT_CAPTURED,
        "labels": [str(getattr(spec, f)) for f in ("task_type", "priority") if has(spec, f)],
        "description_markdown": task_spec_to_github_issue(spec),
    }


def _yaml_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def task_spec_to_yaml_sketch(spec: BaseModel) -> str:
    def scalar(name: str, quoted: bool = False) -> str:
        if not has(spec, name):
            return f"{name}:   # {NOT_CAPTURED}"
        value = getattr(spec, name)
        if isinstance(value, bool):
            return f"{name}: {str(value).lower()}"
        return f'{name}: "{_yaml_escape(str(value))}"' if quoted else f"{name}: {value}"

    def block(name: str) -> list[str]:
        if not has(spec, name):
            return [f"{name}:   # {NOT_CAPTURED}"]
        return [f"{name}:", *[f"  - {x}" for x in _items(spec, name)]]

    lines = [
        scalar("task_type"),
        scalar("priority"),
        scalar("objective", quoted=True),
        *block("must_have"),
        *block("nice_to_have"),
        *block("exclusions"),
        *block("constraints"),
        scalar("human_handoff"),
    ]
    if not has(spec, "output_format"):
        lines.append(scalar("output_format"))
    elif spec.output_format:
        lines.append(f'output_format: "{_yaml_escape(str(spec.output_format))}"')
    if not has(spec, "open_questions"):
        lines.append(scalar("open_questions"))
    elif spec.open_questions:
        lines.append("open_questions:")
        lines.extend(f"  - {_yaml_escape(q)}" for q in _items(spec, "open_questions"))
    return "\n".join(lines)


def task_spec_to_agent_workflow_brief(spec: BaseModel) -> str:
    """High-level bullets for LangGraph / workflow design discussions."""
    missing = f"   - _{NOT_CAPTURED}_"
    steps = [
        f"1. **Classify** incoming user intent against task `{_text(spec, 'task_type')}`.",
        "2. **Satisfy must_have** via tools or retrieval:",
    ]
    if not has(spec, "must_have"):
        steps.append(missing)
    elif spec.must_have:
        steps.extend(f"   - {m}" for m in _items(spec, "must_have"))
    else:
        steps.append("   - _(define tools after open questions)_")
    if not has(spec, "exclusions"):
        steps.append(f"3. **Guardrails**: {NOT_CAPTURED}. Someone has to re-read the request.")
    elif spec.exclusions:
        steps.append("3. **Guardrails**: refuse or escalate when topic matches:")
        steps.extend(f"   - {e}" for e in _items(spec, "exclusions"))
    else:
        steps.append("3. **Guardrails**: none specified — add policy review.")
    if not has(spec, "human_handoff"):
        steps.append(f"4. **HITL**: {NOT_CAPTURED}. Nobody knows whether a person is needed.")
    elif spec.human_handoff:
        steps.append("4. **HITL**: route to human queue when confidence low or exclusion hit.")
    else:
        steps.append("4. **HITL**: not required by spec (revisit for production).")
    if not has(spec, "open_questions"):
        steps.append(f"5. **Open discovery** before build: {NOT_CAPTURED}.")
    elif spec.open_questions:
        steps.append("5. **Open discovery** before build:")
        steps.extend(f"   - {q}" for q in _items(spec, "open_questions"))
    return "\n".join(steps)


def unused_fields(spec: BaseModel) -> list[str]:
    """Fields the schema has that no formatter knows a role for (for example a catch-all `details`)."""
    return [name for name in type(spec).model_fields if name not in FORMATTER_FIELDS]


def missing_fields(spec_or_schema: Any) -> list[str]:
    """Fields the four downstream formatters rely on that this schema does not capture."""
    return [name for name in FORMATTER_FIELDS if not has(spec_or_schema, name)]


# ---------------------------------------------------------------- sample inputs
REQUESTS = {
    "A": (
        "Can we build a small dashboard for sales that shows trends by region and product line? "
        "It should be simple and export to PDF."
    ),
    "B": (
        "I need a chatbot for support docs, but it should not answer billing questions and "
        "it should hand those off to a person."
    ),
    "C": (
        "Make a script that cleans our customer CSVs because the country field is a mess and "
        "dates come in different formats."
    ),
}
EXPECTED_TYPE = {"A": "dashboard", "B": "chatbot", "C": "script"}

# Appendix: messages where `task_type` is too narrow.
APPENDIX = {
    "Bug-shaped": "The dashboard kind of freezes sometimes when I upload a CSV and then click around too fast.",
    "Research-shaped": "Compare two small open models on tool use with finance tasks; maybe reflection helps.",
    "Agent-shaped": "Internal assistant for policy Q&A, summarize uploads, escalate risky stuff to legal.",
}
