"""
The overall picture: one properly engineered agent system, and where each session fits.

The same map is used three ways:
  - Day overview pages: the whole map with that day's components in colour
  - Every lab page:     the map with that lab's component highlighted ("you are here")
  - Start page:         the full map

Component wording follows the session titles and key-takeaway slides of the two decks.
"""

from dataclasses import dataclass, field

import streamlit as st

from core import ui


@dataclass(frozen=True)
class Component:
    id: str
    day: int
    session: int
    name: str                 # the building block
    session_title: str        # as on the slides
    question: str             # the engineering question this block answers
    takeaways: tuple[str, ...]
    labs: tuple[tuple[str, str], ...] = field(default=())   # (page file, label)


COMPONENTS: dict[str, Component] = {c.id: c for c in [
    Component(
        "d1s1", 1, 1, "State & control flow", "Foundations of agent design and task decomposition",
        "What does the agent know right now, and what is it allowed to do next?",
        ("Agents are state machines", "State is the source of truth", "Tools are transitions",
         "Control flow must be explicit"),
        (("views/d1s1_stateful_agent.py", "Lab 1 · Stateful agent with one tool"),),
    ),
    Component(
        "d1s2", 1, 2, "Reasoning at test time", "Making the agent smarter",
        "How much thinking do we buy per task, and how do we check it before acting on it?",
        ("Intelligence is structured search", "Test-time compute trades latency for reliability",
         "Validation lowers propagation error"),
        (("views/d1s2_planner_judge.py", "Lab 2 · Single agent vs planner + judge"),),
    ),
    Component(
        "d1s3", 1, 3, "Human oversight", "Adding human oversight to your system",
        "Which actions may the agent take alone, and where must a person decide?",
        ("Autonomy without escalation is risk", "Authority boundaries must be explicit",
         "Interrupt ≠ failure; it is governance"),
        (("views/d1s3_hitl.py", "Lab 3 · Human-in-the-loop gate"),),
    ),
    Component(
        "d1s4", 1, 4, "Multi-agent structure", "From single agents to multi-agent systems",
        "When is one agent enough, and who is responsible for what once it isn't?",
        ("More agents ≠ more capability", "Coordination tax is real", "Pattern defines scaling behavior"),
        (("views/d1s4_multi_agent.py", "Lab 4 · From one agent to a team"),),
    ),
    Component(
        "d1s5", 1, 5, "Communication", "Communication patterns in multi-agent systems",
        "How does information travel between agents, and what does each one get to see?",
        ("Topology defines structure", "Protocol defines signal flow", "Hybrid systems dominate production"),
        (("views/d1s5_communication.py", "Lab 5 · Exchange a communication pattern"),),
    ),
    Component(
        "d2s1", 2, 1, "Contracts & structured data", "From unstructured and multimodal inputs to structured agent-ready data",
        "How does messy input become data the next step can rely on?",
        ("Reasoning is probabilistic. Execution must be deterministic.",
         "Schemas are contracts between cognition and action.",
         "Validation is a reliability boundary, not formatting."),
        (("views/d2s1a_chaos_to_structure.py", "Lab 1a · Stakeholder chaos to structure"),
         ("views/d2s1b_json_trap.py", "Lab 1b · The JSON trap and validated handoffs")),
    ),
    Component(
        "d2s2", 2, 2, "Memory", "Memory design and shared context strategies",
        "What should the agent remember, when is it written, and how does it come back?",
        ("Memory is not storage. It is influence", "Episodic memory preserves task history",
         "Procedural memory encodes reusable routines", "Retrieval shapes downstream reasoning paths"),
        (("views/d2s2_memory.py", "Lab 2 · Episodic + procedural memory"),),
    ),
    Component(
        "d2s3", 2, 3, "Models & architecture", "Choosing the right models and architectural patterns for agent reasoning",
        "Which model does which job, and when is thinking worth its latency and cost?",
        ("Model choice is an architectural decision", "Thinking mode trades compute for reliability",
         "Dense vs MoE affects throughput and stability"),
        (("views/d2s3_planner_thinking.py", "Lab 3 · Thinking vs no-thinking, dense vs MoE"),),
    ),
    Component(
        "d2s4", 2, 4, "Observability", "Observability, monitoring, and benchmarking",
        "Can we see what the agent did, replay it, and tell whether it is stable?",
        ("Agents are stochastic distributed systems", "Logging state transitions exposes hidden drift",
         "Stability is measurable", "Small input perturbations reveal fragility"),
        (("views/d2s4_logging_checkpoints.py", "Lab 4 · Log transitions, inspect checkpoints"),),
    ),
    Component(
        "d2s5", 2, 5, "Security & governance", "Security, guardrails, and secure execution environments",
        "What can go wrong on purpose, and which layer stops it?",
        ("Agents introduce new attack surfaces", "Memory can be poisoned", "Tools can be misused",
         "Validation and governance must be layered"),
        (("views/d2s5_unsafe_scenarios.py", "Lab 5 · Unsafe agent scenarios (discussion)"),),
    ),
]}

DAY_TITLES = {
    1: ("Building the agent", "Foundations and multi-agent design"),
    2: ("Making it production-grade", "Data contracts, memory, models, observability and security"),
}

_DAY_COLOURS = {1: ("#dbeafe", "#2f7de1"), 2: ("#dcfce7", "#1fa37a")}   # (fill, border)
_HIGHLIGHT = ("#fde68a", "#d97706")
_MUTED = ("#f3f4f6", "#c3c8d1")


# Hand-placed layout (x, y, width, height) on a 1000 x 440 canvas, so the picture is the same everywhere.
_BOXES: dict[str, tuple[int, int, int, int]] = {
    "d2s5": (20, 8, 960, 40),      # band across the top
    "d2s3": (235, 84, 180, 56),
    "d1s2": (455, 84, 180, 56),
    "user": (20, 196, 100, 56),
    "d2s1": (138, 196, 198, 56),
    "d1s1": (455, 190, 180, 68),
    "d1s3": (680, 196, 150, 56),
    "tools": (860, 196, 120, 56),
    "d2s2": (235, 314, 180, 56),
    "d1s4": (455, 314, 180, 56),
    "d1s5": (702, 314, 138, 56),
    "peers": (860, 314, 120, 56),
    "d2s4": (20, 392, 960, 40),    # band across the bottom
}
_CONTEXT = {"user": "Request", "tools": "Tools & actions", "peers": "Other agents"}
_BAND_NOTE = {
    "d2s5": "policy on every tool call, memory write and message",
    "d2s4": "logs every transition, checkpoints every step",
}
# (path, label, label x, label y); arrows are drawn in the page's text colour
_ARROWS: list[tuple[str, str, int, int]] = [
    ("M120 224 H134", "", 0, 0),
    ("M336 224 H451", "validated data", 394, 216),
    ("M635 224 H676", "", 0, 0),
    ("M830 224 H856", "", 0, 0),
    ("M920 196 V166 H622 V186", "tool result", 770, 160),
    ("M415 112 H451", "", 0, 0),
    ("M545 144 V186", "plan / judge", 503, 170),
    ("M455 244 L419 314", "recall / store", 386, 284),
    ("M545 258 V310", "delegate", 578, 289),
    ("M635 342 H698", "handoffs", 667, 334),
    ("M840 342 H856", "", 0, 0),
]
_BIDIRECTIONAL = {6, 7, 10}


def svg(day: int | None = None, highlight: str | None = None) -> str:
    """
    The system map as inline SVG.

    day        colour only that day's components (None: both days)
    highlight  one component drawn as "you are here"; everything else is muted
    """
    def style(cid: str) -> tuple[str, str, float, str]:
        if cid in _CONTEXT:
            return "#e5e7eb", "#9ca3af", 1, "#374151"
        c = COMPONENTS[cid]
        if highlight:
            return (*_HIGHLIGHT, 3, "#111827") if cid == highlight else (*_MUTED, 1, "#6b7280")
        if day is None or c.day == day:
            return (*_DAY_COLOURS[c.day], 2, "#111827")
        return (*_MUTED, 1, "#6b7280")

    parts = [
        '<svg viewBox="0 0 1000 440" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Map of the agent system built across both days" '
        'style="width:100%;height:auto;font-family:Helvetica,Arial,sans-serif;color:inherit">',
        '<defs><marker id="sm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="currentColor" opacity="0.6"/></marker></defs>',
    ]
    for i, (path, label, lx, ly) in enumerate(_ARROWS):
        start = ' marker-start="url(#sm-arrow)"' if i in _BIDIRECTIONAL else ""
        parts.append(f'<path d="{path}" fill="none" stroke="currentColor" stroke-opacity="0.55" stroke-width="1.5" '
                     f'marker-end="url(#sm-arrow)"{start}/>')
        if label:
            parts.append(f'<text x="{lx}" y="{ly}" font-size="11" text-anchor="middle" fill="currentColor" '
                         f'opacity="0.75">{label}</text>')
    for cid, (x, y, w, h) in _BOXES.items():
        fill, border, width, font = style(cid)
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{border}" '
                     f'stroke-width="{width}"/>')
        cx = x + w / 2
        if cid in _CONTEXT:
            parts.append(f'<text x="{cx}" y="{y + h / 2 + 4}" font-size="12" text-anchor="middle" '
                         f'fill="{font}">{_CONTEXT[cid]}</text>')
            continue
        c = COMPONENTS[cid]
        name = c.name.replace("&", "&amp;")
        if cid in _BAND_NOTE:
            parts.append(f'<text x="{x + 16}" y="{y + 25}" font-size="13" font-weight="700" fill="{font}">{name}'
                         f'<tspan font-weight="400" font-size="11" dx="10">Day {c.day} · Session {c.session}</tspan></text>')
            parts.append(f'<text x="{x + w - 16}" y="{y + 25}" font-size="11" text-anchor="end" fill="{font}">'
                         f'{_BAND_NOTE[cid]}</text>')
        else:
            parts.append(f'<text x="{cx}" y="{y + h / 2 - 2}" font-size="13" font-weight="700" text-anchor="middle" '
                         f'fill="{font}">{name}</text>')
            parts.append(f'<text x="{cx}" y="{y + h / 2 + 15}" font-size="11" text-anchor="middle" fill="{font}">'
                         f'Day {c.day} · Session {c.session}</text>')
    parts.append("</svg>")
    return "".join(parts)


def show_map(day: int | None = None, highlight: str | None = None) -> None:
    st.markdown(f'<div style="margin:0.4rem 0 0.8rem">{svg(day, highlight)}</div>', unsafe_allow_html=True)


def where_this_fits(component_id: str, responsible: str, builds_on: str, breaks_without: str) -> None:
    """
    The "you are here" block under each lab header: the system map with this lab's
    component highlighted, and three lines that place it in the overall picture.
    """
    c = COMPONENTS[component_id]
    st.markdown(
        f"""<div class="lab-fit"><div class="lab-task-label">Where this fits · {c.name}</div>
        {c.question}</div>""",
        unsafe_allow_html=True,
    )
    show_map(highlight=component_id)
    cols = st.columns(3, gap="large")
    cols[0].markdown(f"**This component is responsible for**  \n{responsible}")
    cols[1].markdown(f"**It builds on**  \n{builds_on}")
    cols[2].markdown(f"**Without it, the system**  \n{breaks_without}")
    ui.page_link(f"views/day{c.day}_overview.py", label=f"Day {c.day} overview: the whole picture",
                 icon=":material/map:")
