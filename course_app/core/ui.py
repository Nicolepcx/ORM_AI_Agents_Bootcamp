"""Shared building blocks so every lab page looks and reads the same."""

import contextlib
import html
import inspect
import json
import textwrap
from pathlib import Path
from typing import Any, Callable, Iterable

import streamlit as st

from core import code_input, llm

REPO = "Nicolepcx/ORM_AI_Agents_Bootcamp"

_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
_APP_DIR = Path(__file__).resolve().parent.parent


def colab_url(notebook_path: str) -> str:
    return f"https://colab.research.google.com/github/{REPO}/blob/main/{notebook_path}"


# ---------------------------------------------------------------- page frame
def page_header(day: int, session: int, title: str, subtitle: str, minutes: int, notebook_path: str | None,
                kind: str = "HANDS-ON") -> None:
    st.caption(f"DAY {day} · SESSION {session} · {kind} · {minutes} MIN")
    st.title(title)
    st.markdown(subtitle)
    if notebook_path:
        st.link_button("Open the full notebook in Colab", colab_url(notebook_path), icon=":material/open_in_new:")


def task_card(task: str, todos: list[str], why: str, remember: str) -> None:
    """
    The hands-on task as given on the slide, the stages of this page, and why:
    the learning goal, taken from the notebook's own explanation.
    """
    st.markdown(
        f"""<div class="lab-task"><div class="lab-task-label">Hands-on task</div><b>{task}</b></div>""",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown("**What you'll do**")
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(todos, 1)))
    with right:
        st.markdown("**Why you're doing this**")
        st.markdown(why)
    st.markdown(
        f"""<div class="lab-takeaway"><div class="lab-task-label">If you remember one thing</div>{remember}</div>""",
        unsafe_allow_html=True,
    )


def step(number: int, title: str, kind: str = "Run", help_text: str = "") -> None:
    """
    A numbered stage. `kind` tells attendees what is expected of them:
    Read · Run · Change · TODO · Check.
    """
    mark = _CIRCLED[number - 1] if 1 <= number <= len(_CIRCLED) else str(number)
    st.markdown(
        f"""<div class="lab-step"><span class="lab-step-kind lab-kind-{kind.lower()}">{html.escape(kind)}</span>
        <span class="lab-step-title">{mark} {html.escape(title)}</span></div>""",
        unsafe_allow_html=True,
    )
    if help_text:
        st.markdown(help_text)


def takeaway(text: str) -> None:
    st.markdown(
        f"""<div class="lab-takeaway"><div class="lab-task-label">Takeaway</div>{text}</div>""",
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    """How the lab differs from the notebook, or anything else worth a quiet aside."""
    st.caption(f":material/info: {text}")


def page_link(path: str, label: str, icon: str | None = None) -> None:
    """A link to another page of the lab; pages that aren't deployed are shown as plain text."""
    if (_APP_DIR / path).exists():
        try:
            st.page_link(path, label=label, icon=icon)
            return
        except Exception:  # noqa: BLE001 - the page exists but isn't registered (e.g. a page run on its own in a test)
            pass
    st.caption(f"{label} (not available in this deployment)")


# ---------------------------------------------------------------- code
def code_panel(title: str, objs: Callable | Iterable[Callable] | str, why: str = "", expanded: bool = False) -> None:
    """
    Collapsible "the code behind this" panel.

    Pass functions/classes rather than strings where possible: the panel then
    shows their real source, so what attendees read is exactly what runs.
    """
    with st.expander(f":material/code: {title}", expanded=expanded):
        if why:
            st.markdown(why)
        if isinstance(objs, str):
            source = textwrap.dedent(objs).strip()
        else:
            objs = [objs] if callable(objs) else list(objs)
            source = "\n\n\n".join(textwrap.dedent(inspect.getsource(o)).strip() for o in objs)
        st.code(source, language="python")


# ---------------------------------------------------------------- hints
def hint_ladder(key: str, hints: list[str], solution: str | None = None, editor_key: str | None = None,
                on_use: Callable[[], None] | None = None, solution_lang: str = "python",
                label: str = "Stuck? Open a hint") -> None:
    """
    Hints in stages, so one problem never ends the exercise:
    each click reveals the next, more specific hint; the last stage shows the solution.

    editor_key  if given, "Use this" puts the solution into that editor
    on_use      alternatively, a callback that applies the solution (for steps without an editor)
    """
    ss = st.session_state
    level_key = f"hint_level__{key}"
    level = ss.get(level_key, 0)
    total = len(hints) + (1 if solution else 0)
    opened = f" · {level}/{total} opened" if level else ""
    with st.expander(f":material/lightbulb: {label}{opened}", expanded=level > 0):
        for i, hint in enumerate(hints[:level], 1):
            st.markdown(f"**Hint {i}**  \n{hint}")
        if solution and level > len(hints):
            st.markdown("**Solution**")
            st.code(textwrap.dedent(solution).strip(), language=solution_lang)
            if editor_key or on_use:
                if st.button("Use this", key=f"hint_use__{key}", icon=":material/check:"):
                    if editor_key:
                        code_input.set_editor(editor_key, textwrap.dedent(solution).strip())
                    if on_use:
                        on_use()
                    st.rerun()
        if level < total:
            nxt = level + 1
            text = "Show the solution" if solution and nxt == total else f"Show hint {nxt} of {len(hints)}"
            if st.button(text, key=f"hint_next__{key}"):
                ss[level_key] = nxt
                st.rerun()
        else:
            st.caption("That's everything. Use the solution and keep going; you can come back to this later.")


def reset_button(editor_key: str, original: str, label: str = "Reset to the working version") -> None:
    if st.button(label, key=f"reset__{editor_key}", icon=":material/restart_alt:"):
        code_input.set_editor(editor_key, textwrap.dedent(original).strip())
        st.rerun()


def editor_feedback(parsed: code_input.Parsed, hint_label: str = "the hints below") -> bool:
    """Show a parse error the way the notebook would, and point to the hints. Returns True if usable."""
    if parsed.ok:
        return True
    st.error(f"{parsed.error}\n\nOpen {hint_label} if you're not sure, or reset to the working version.")
    return False


def check_yourself(questions: list[tuple[str, str]], title: str = "Check yourself", reveal: str = "Reveal") -> None:
    """Predict first, then reveal."""
    st.markdown(f"#### {title}")
    for question, answer in questions:
        st.markdown(f"**{question}**")
        with st.expander(reveal):
            st.markdown(answer)


# ---------------------------------------------------------------- running things
@contextlib.contextmanager
def run_guard(what: str = "The run"):
    """
    Wrap a model run: a spent budget becomes a friendly notice, any other error is shown
    the way it would appear in the notebook instead of breaking the page.
    """
    try:
        yield
    except llm.BudgetExceeded as e:
        st.warning(str(e))
    except Exception as e:  # noqa: BLE001 - attendees should see what went wrong
        st.error(f"**{what} stopped with an error**, as it would in the notebook:\n\n`{type(e).__name__}: {str(e)[:600]}`")


def progress_done(lab: str, stage: str) -> None:
    """Remember that this stage of a lab has been run, for the overview pages."""
    st.session_state.setdefault("progress", {}).setdefault(lab, set()).add(stage)


def progress_of(lab: str) -> set[str]:
    return st.session_state.get("progress", {}).get(lab, set())


# ---------------------------------------------------------------- LangGraph views
def graph_dot(wiring: code_input.Wiring, visited: Iterable[str] = (), labels: dict[str, str] | None = None) -> str:
    """Graphviz source for a wiring: solid = fixed edge, dashed = conditional edge. Visited nodes are filled."""
    visited, labels = set(visited), labels or {}
    lines = [
        "digraph G {", '  rankdir=LR; bgcolor="transparent"; pad=0.1; nodesep=0.35; ranksep=0.5;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#8a94a6", '
        'fillcolor="#f3f5f9", fontcolor="#1f2937"];',
        '  edge [color="#8a94a6", fontname="Helvetica", fontsize=9, fontcolor="#6b7280"];',
        f'  "{code_input.START}" [label="START", shape=oval, fillcolor="#e5e7eb"];',
        f'  "{code_input.END}" [label="END", shape=oval, fillcolor="#e5e7eb"];',
    ]
    for name in wiring.nodes:
        fill = ' fillcolor="#cfe2ff", color="#2f7de1", penwidth=2' if name in visited else ""
        lines.append(f'  "{name}" [label="{labels.get(name, name)}"{fill}];')
    for a, b in wiring.edges:
        lines.append(f'  "{a}" -> "{b}";')
    for src, router, mapping in wiring.conditionals:
        if mapping:
            for label, target in mapping.items():
                shown = "END" if label == code_input.END else label
                lines.append(f'  "{src}" -> "{target}" [style=dashed, label="{shown}"];')
        else:
            lines.append(f'  "{src}" -> "{src}__router" [style=dashed, arrowhead=none];')
            lines.append(f'  "{src}__router" [label="{router}()", shape=diamond, fillcolor="#fff7e0", color="#d4a017"];')
    lines.append("}")
    return "\n".join(lines)


def show_graph(wiring: code_input.Wiring, visited: Iterable[str] = (), labels: dict[str, str] | None = None) -> None:
    st.graphviz_chart(graph_dot(wiring, visited, labels), width="stretch")


def _short(value: Any, limit: int = 700) -> str:
    text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + " …"


def show_messages(messages: Iterable[Any], limit: int = 1800) -> None:
    """Render LangChain messages as a readable transcript: who said what, which tool was called with what."""
    for m in messages:
        kind = getattr(m, "type", "")
        content = getattr(m, "content", "")
        if isinstance(content, list):  # content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        if kind == "human":
            with st.chat_message("user"):
                st.markdown(_short(content, limit))
        elif kind == "ai":
            with st.chat_message("assistant"):
                for call in getattr(m, "tool_calls", None) or []:
                    st.markdown(f":material/build: **calls** `{call['name']}`")
                    st.code(json.dumps(call.get("args", {}), indent=2, ensure_ascii=False), language="json")
                if content:
                    st.markdown(_short(content, limit))
        elif kind == "tool":
            with st.chat_message("tool", avatar=":material/build:"):
                st.caption(f"result of `{getattr(m, 'name', 'tool')}`")
                st.code(_short(content, 900), language="json")
        elif kind == "system":
            with st.chat_message("system", avatar=":material/settings:"):
                st.caption(_short(content, 500))


def metric_row(items: list[tuple[str, Any]] | dict[str, Any]) -> None:
    items = list(items.items()) if isinstance(items, dict) else items
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


# ---------------------------------------------------------------- styles
def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1150px; padding-top: 2.5rem; }
        .lab-task, .lab-takeaway, .lab-fit {
            border-radius: 10px; padding: 0.9rem 1.1rem; margin: 0.8rem 0 1.2rem;
            border: 1px solid rgba(127,127,127,0.25);
        }
        .lab-task { border-left: 5px solid #2f7de1; background: rgba(47,125,225,0.07); }
        .lab-takeaway { border-left: 5px solid #1fa37a; background: rgba(31,163,122,0.07); }
        .lab-fit { border-left: 5px solid #8b5cf6; background: rgba(139,92,246,0.06); margin-bottom: 0.4rem; }
        .lab-task-label {
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; opacity: 0.7; margin-bottom: 0.25rem;
        }
        .lab-step { margin: 2.2rem 0 0.6rem; padding-top: 1.1rem; border-top: 1px solid rgba(127,127,127,0.25); }
        .lab-step-title { font-size: 1.3rem; font-weight: 650; vertical-align: middle; }
        .lab-step-kind {
            font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
            padding: 0.18rem 0.5rem; border-radius: 999px; margin-right: 0.55rem; vertical-align: middle;
            border: 1px solid rgba(127,127,127,0.35);
        }
        .lab-kind-read { background: rgba(127,127,127,0.12); }
        .lab-kind-run { background: rgba(47,125,225,0.14); border-color: rgba(47,125,225,0.5); }
        .lab-kind-change { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.55); }
        .lab-kind-todo { background: rgba(239,68,68,0.13); border-color: rgba(239,68,68,0.5); }
        .lab-kind-check { background: rgba(31,163,122,0.14); border-color: rgba(31,163,122,0.5); }
        .lab-kind-discuss { background: rgba(139,92,246,0.14); border-color: rgba(139,92,246,0.5); }
        </style>
        """,
        unsafe_allow_html=True,
    )
