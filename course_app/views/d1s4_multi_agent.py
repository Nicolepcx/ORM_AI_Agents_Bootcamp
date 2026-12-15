import json
import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit.runtime.scriptrunner import get_script_run_ctx

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import multi_agent as ma

LAB = "d1s4_multi_agent"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session
WIRING_KEY = f"{LAB}_wiring"

ui.page_header(
    day=1, session=4,
    title="From one agent to a team",
    subtitle=(
        "One agent with one prompt can plan, research and write. It gets harder to debug and harder to scale as the "
        "request grows. Here you run that baseline, then refactor it into a **hierarchical team**: a **lead agent** "
        "that decides when to delegate, two **specialists** with their own skills, and a final **synthesis** step. "
        "The run produces a real report and real frontend files."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_1_HANDS_ON_SESSION_4_hierarchical_agent_teams.ipynb",
)
sm.where_this_fits(
    "d1s4",
    responsible="who does which part of a larger task: a lead agent that routes, specialists with narrow prompts, "
                "and explicit handoffs between them.",
    builds_on="the stateful loop from session 1. Every agent in the team is that loop, or a single node of it.",
    breaks_without="is one prompt that has to juggle planning, research, reasoning and writing, with no place to "
                   "inspect where quality breaks down.",
)
ui.task_card(
    task="Turn your existing agent into a two-agent workflow and test how responsibilities and handoffs change "
         "system behavior",
    todos=[
        "**① Read the refactor:** the single-agent baseline next to the hierarchical workflow, and what each is good at.",
        "**② Run the baseline:** one agent, one search tool, the whole task.",
        "**③ TODO, wire in the lead agent:** add the missing edges so the graph has an entry point and a routing decision.",
        "**④ Run the team:** watch the lead route, the specialists work, and inspect every handoff.",
        "**⑤ Compare:** time, model calls, searches, and what you can inspect. Then send a simple prompt.",
        "**⑥ Check yourself.**",
    ],
    why=(
        "The point of the refactor is not that multi-agent is always better.\n"
        "- **Delegation** can make larger tasks easier to reason about, while keeping specialist outputs explicit.\n"
        "- **Responsibilities:** the lead agent stays focused on coordination. Specialists get narrower prompts.\n"
        "- **Handoffs are a design choice:** the frontend specialist does not get the consulting report. It gets a "
        "compact handoff plus its own research. What crosses between agents shapes what they build.\n"
        "- **It costs something:** more orchestration code, more model calls, more decisions about routing, limits "
        "and shared context."
    ),
    remember="Start with one agent. Split responsibilities only when the task complexity justifies it, and decide "
             "on purpose what each agent gets to see.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def make_models() -> ma.Models:
    """One model per role, as in the notebook. Created here so every call counts against this session's budget."""
    return ma.Models(
        lead=llm.chat_model(max_tokens=2500),
        query=llm.chat_model(llm.MODEL_SMALL, max_tokens=600),
        report=llm.chat_model(max_tokens=4000),
        frontend=llm.chat_model(max_tokens=12000),
    )


class LiveLog:
    """Writes the run's log lines into an `st.status` box as they happen."""

    def __init__(self, status):
        self.status, self.started, self.pending = status, time.time(), []

    def __call__(self, message: str) -> None:
        line = f"`{time.time() - self.started:5.1f}s` {message}"
        if get_script_run_ctx(suppress_warning=True) is None:   # a tool running on a worker thread
            self.pending.append(line)
            return
        self.flush()
        self.status.write(line)

    def flush(self) -> None:
        while self.pending:
            self.status.write(self.pending.pop(0))


def parse_wiring(text: str) -> code_input.Parsed:
    return code_input.parse_graph_wiring(text, ma.NODE_FUNCTIONS, ma.ROUTERS)


def wiring_status(text: str) -> tuple[code_input.Parsed, str | None, list[str]]:
    """(parsed, LangGraph's compile error, what is still missing compared with the notebook's graph)."""
    parsed = parse_wiring(text)
    if not parsed.ok:
        return parsed, None, []
    return parsed, ma.compile_error(parsed.value), ma.wiring_gaps(parsed.value)


def wiring_for_run() -> tuple[code_input.Wiring, bool]:
    """Your wiring from step ③ if it is complete, otherwise the reference wiring. Later steps are never blocked."""
    parsed, error, gaps = wiring_status(ss.get(f"{WIRING_KEY}__text", ma.TODO_WIRING))
    if parsed.ok and not error and not gaps:
        return parsed.value, True
    return ma.reference_wiring(), False


def path_text(nodes: list[str], finished: bool = True) -> str:
    return " → ".join(["START", *[f"`{n}`" for n in nodes], "END" if finished else "…  (stopped)"])


def run_multi_live(prompt: str, label: str) -> dict:
    wiring, yours = wiring_for_run()
    with st.status(label, expanded=True) as status:
        log = LiveLog(status)
        ctx = ma.RunContext(budget=llm.budget(), on_log=log)
        result = ma.run_multi_agent(make_models(), ctx, wiring, prompt)
        log.flush()
        if result["error"]:
            status.update(label=f"Stopped after {result['seconds']} s", state="error")
        else:
            status.update(label=f"Done in {result['seconds']} s", state="complete", expanded=False)
    result["your_wiring"], result["wiring"] = yours, wiring
    return result


def language_of(name: str) -> str:
    return "css" if name.endswith(".css") else "javascript" if name.endswith(".js") else "html"


def show_sources(searches: list[dict]) -> None:
    for s in searches:
        st.markdown(f"**{s['by']}** searched: *{s['query']}*")
        for src in s.get("sources", []):
            st.markdown(f"- [{src['title']}]({src['url']})")


# ---------------------------------------------------------------- ① read
ui.step(1, "The refactor: from one agent to a hierarchical workflow", "Read")
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Baseline: single agent**")
    ui.show_graph(ma.SINGLE_WIRING, labels={"agent": "Single Agent", "tools": "Search Tool"})
    st.markdown(
        "The baseline gives one agent too many responsibilities:\n"
        "- understand the task\n- decide what to research\n- run searches\n- synthesize the findings\n"
        "- write the final artifact\n\n"
        "That can work for small prompts, but it becomes harder to debug and harder to scale once the request "
        "becomes more complex."
    )
with right:
    st.markdown("**Refactor: hierarchical workflow**")
    _ref = ma.reference_wiring()
    ui.show_graph(
        code_input.Wiring(nodes=_ref.nodes, edges=_ref.edges, conditionals=[
            ("lead", "route_after_lead", {"Complex": "consulting_specialist", "Simple: direct answer": code_input.END})]),
        labels=ma.NODE_LABELS,
    )
    st.markdown(
        "This version uses a more defined path instead of fully dynamic delegation:\n"
        "- the **lead agent** decides whether to answer directly or use the specialist path\n"
        "- a **consulting report specialist** loads its skill and writes a real report\n"
        "- a **frontend implementation specialist** loads its skill and creates real files\n"
        "- a final **synthesizer** combines both into one response"
    )
st.caption("Solid arrow: always taken. Dashed arrow: chosen by a router.")
st.markdown(
    "**Important design choice.** The frontend specialist does **not** build the page directly from the consulting "
    "report structure. It receives a compact product/UX handoff plus separate learning-platform landing-page "
    "research. Only selected insights, such as pain points and trust requirements, flow across. "
    "This keeps the two tasks related but still distinct."
)
st.markdown("#### Single agent vs multi-agent")
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**Single agent strengths**\n- simpler to build\n- fewer moving parts\n"
                "- good for short or well-bounded tasks")
    st.markdown("**Single agent weaknesses**\n"
                "- one prompt has to juggle planning, research, reasoning, and writing\n"
                "- harder to inspect where quality breaks down\n"
                "- harder to scale when tasks become broader or more open-ended")
with c2:
    st.markdown("**Multi-agent strengths**\n- the lead agent can stay focused on coordination\n"
                "- specialists can use narrower prompts and clearer responsibilities\n"
                "- delegation makes complex tasks easier to debug and extend")
    st.markdown("**Multi-agent tradeoffs**\n- more orchestration code\n- more model calls\n"
                "- more design choices around routing, limits, and shared context")
st.markdown("A useful rule of thumb: start with one agent, then split responsibilities only when the task "
            "complexity justifies it.")

ui.code_panel("Part 1: the single-agent baseline", [ma.SingleAgentState, ma.route_after_single_agent, ma.build_single_agent_app],
              "One model with one tool bound to it, and the loop from session 1. `SINGLE_AGENT_SYSTEM` tells it to "
              "handle planning, research, synthesis and writing itself.")
ui.code_panel("Part 2: state and the schemas of the handoffs",
              [ma.LeadDecision, ma.SearchQueries, ma.FrontendHandoff, ma.MultiAgentState],
              "`LeadDecision` is what the lead agent returns. `FrontendHandoff` is the only part of the consulting "
              "work that the frontend specialist gets to see.")
ui.code_panel("Part 2: what the specialists do before they write",
              [ma.plan_search_queries, ma.build_search_context, ma.build_frontend_handoff,
               ma.build_frontend_research_context],
              "Each specialist plans its own search queries and runs its own research.")
ui.code_panel("Part 2: the frontend specialist's tools", [ma.ProjectFiles, ma.make_file_tools, ma.build_frontend_agent],
              "A tool-using agent with three file tools. In the lab the files live in memory, per run.")
ui.code_panel("Part 2: the four nodes, the router and the graph", [ma.route_after_lead, ma.build_multi_agent_app],
              "`lead_agent_node`, `consulting_specialist_node`, `frontend_specialist_node` and `synthesizer_node`, "
              "as in the notebook.")
ui.note("Where the lab differs from the notebook: models and web search run through OpenRouter instead of OpenAI. "
        "The two skills are bundled with the lab instead of being downloaded from Google Drive.")
ui.note("Safety changes: the notebook's `python_repl_tool` is removed, because it would execute model-written code on "
        f"the server. The file tools write to memory that belongs to your run, never to disk, at most {ma.MAX_FILES} "
        f"files of {ma.MAX_FILE_BYTES // 1000} kB each.")
ui.note(f"Caps per run: single agent at most {ma.SINGLE_MAX_SEARCHES} searches. Consulting specialist at most "
        f"{ma.CONSULTING_MAX_QUERIES} search queries (notebook: 3), frontend research at most {ma.FRONTEND_MAX_QUERIES} "
        f"(notebook: 2). The frontend agent stops after `recursion_limit={ma.FRONTEND_RECURSION_LIMIT}`, which is at most "
        f"{ma.FRONTEND_RECURSION_LIMIT // 2} model calls. The report is asked to stay under about 700 words.")

# ---------------------------------------------------------------- ② baseline
ui.step(2, "Run the baseline: one agent does everything", "Run",
        "This is the notebook's request for the single agent. It has one tool, `internet_search`, and one prompt. "
        "Before you run it, think about what you will be able to inspect afterwards.")
single_prompt = st.text_area("Request for the single agent", ma.SINGLE_AGENT_PROMPT, height=210, key=f"{LAB}_single_prompt")
if st.button("Run the single agent", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_single"):
    with ui.run_guard("The single-agent run"):
        with st.status("Running the single agent…", expanded=True) as status:
            log = LiveLog(status)
            ctx = ma.RunContext(budget=llm.budget(), on_log=log)

            def on_step(n, node):
                log.flush()
                status.write(f"step {n}: `{node}`" + ("  (model call)" if node == "agent" else "  (web search)"))

            result = ma.run_single_agent(make_models(), ctx, single_prompt, on_step=on_step)
            if result["error"]:
                status.update(label="Stopped by the recursion limit", state="error")
            else:
                status.update(label=f"Done in {result['seconds']} s", state="complete", expanded=False)
        lab["single"] = result
        ui.progress_done(LAB, "single")
if "single" in lab:
    r = lab["single"]
    st.markdown(f"**Path through the graph:** {path_text([n for n, _ in r['steps']], finished=not r['error'])}")
    ui.metric_row([("Seconds", r["seconds"]), ("Model calls", r["model_calls"]), ("Web searches", r["search_count"])])
    if r["error"]:
        st.error(f"The run was stopped: `{r['error']}`")
    if r["final"]:
        with st.container(border=True, height=420):
            st.markdown(r["final"])
    if r["searches"]:
        with st.expander(f"Sources the search tool returned ({sum(len(s.get('sources', [])) for s in r['searches'])})"):
            show_sources(r["searches"])
    with st.expander("Every message of the run"):
        for node, messages in r["steps"]:
            st.caption(f"node `{node}`")
            ui.show_messages(messages)
    st.markdown(
        "One agent planned, searched, synthesized and wrote. You get one answer and one list of messages. "
        "If the positioning is weak, was it the research, the reasoning or the writing? There is no separate "
        "output to check. Note also what it did **not** produce: there is no landing page, because one prompt "
        "and one search tool cannot write files."
    )

# ---------------------------------------------------------------- ③ TODO: the lead agent's edges
ui.step(3, "Wire in the lead agent", "TODO",
        "This is the notebook's TODO: `# TODO add a lead agent as an edge`. All four nodes are added and the "
        "specialists are chained, but nothing leads to the lead agent yet. **Add its edges:** the entry edge from "
        "`START`, and the conditional edges after the lead that use the router `route_after_lead`.")
ui.code_panel("The router you need: route_after_lead", ma.route_after_lead,
              "It returns `END` if the lead agent already wrote a `final_answer` (a simple request), otherwise "
              "`\"consulting_specialist\"`. The path map of `add_conditional_edges` translates those two return "
              "values into the next node.", expanded=True)
left, right = st.columns([1.2, 1], gap="large")
with left:
    wiring_text = code_input.editor(ma.TODO_WIRING, WIRING_KEY, lines=(14, 24))
parsed, compile_err, gaps = wiring_status(wiring_text)
with right:
    if parsed.ok:
        ui.show_graph(parsed.value, labels=ma.NODE_LABELS)
        st.caption("Your graph, drawn from the editor. Solid arrow: always taken. Dashed arrow: chosen by the router.")
ui.editor_feedback(parsed)
if parsed.ok:
    if compile_err:
        st.error(f"**LangGraph refuses to compile this graph:**\n\n`ValueError: {compile_err}`")
    if gaps:
        st.warning("**Still missing, compared with the notebook's graph:**\n\n" + "\n".join(f"- {g}" for g in gaps)
                   + ("" if compile_err else "\n\nLangGraph compiles this graph without complaint. "
                      "It does not check that every node can be reached."))
    if not compile_err and not gaps:
        st.success("This graph compiles and matches the notebook: `START → lead`, then the lead either ends the run "
                   "or hands over to the specialists. Step ④ runs with your wiring.")
ui.reset_button(WIRING_KEY, ma.TODO_WIRING, label="Reset to the starting version")
ui.hint_ladder(
    WIRING_KEY,
    hints=[
        "Two things are missing. First, an **entry point**: LangGraph needs to know which node runs first. "
        "Second, a **decision** after the lead agent: answer directly, or delegate.",
        "The entry point is a normal edge from `START`: `multi_agent_graph.add_edge(START, \"...\")`. "
        "The decision is `multi_agent_graph.add_conditional_edges(source, router, path_map)`: the source is the "
        "node that just ran, the router is `route_after_lead`.",
        "`route_after_lead` returns either `\"consulting_specialist\"` or `END`. So the path map is "
        "`{\"consulting_specialist\": \"consulting_specialist\", END: END}`, the source is `\"lead\"`, and the entry "
        "edge is `add_edge(START, \"lead\")`.",
    ],
    solution=ma.REFERENCE_WIRING,
    editor_key=WIRING_KEY,
)

# ---------------------------------------------------------------- ④ run the team
ui.step(4, "Run the team with live progress", "Run",
        "The run uses `multi_agent_app.stream(...)` instead of `invoke(...)`, so you see live updates while the graph "
        "runs: lead-agent routing, consulting search and report generation, frontend tool calls and file creation, "
        "and the final synthesis. **One run takes about two minutes** and makes roughly 8 to 12 model calls and 3 searches.")
_wiring, _yours = wiring_for_run()
if _yours:
    st.success("This run uses **your wiring** from step ③.")
else:
    st.info("Your wiring from step ③ is not complete yet, so this run uses the **reference wiring** from the "
            "notebook. You can go back to step ③ at any time; nothing here is blocked.")
multi_prompt = st.text_area("Request for the team", ma.MULTI_AGENT_PROMPT, height=230, key=f"{LAB}_multi_prompt")
if st.button("Run the multi-agent workflow", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_multi"):
    with ui.run_guard("The multi-agent run"):
        lab["multi"] = run_multi_live(multi_prompt, "Running the team… this takes about two minutes")
        ui.progress_done(LAB, "multi")
if "multi" in lab:
    r = lab["multi"]
    state, files = r["state"], r["files"]
    decision = state.get("lead_decision") or {}
    report = state.get("consulting_report", "")
    handoff = state.get("frontend_handoff", "")
    st.markdown(f"**Path through the graph:** {path_text(r['path'], finished=not r['error'])}"
                f"  \nRun with {'your wiring' if r['your_wiring'] else 'the reference wiring'}.")
    ui.show_graph(r["wiring"], visited=r["path"], labels=ma.NODE_LABELS)
    ui.metric_row([("Seconds", r["seconds"]), ("Model calls", r["model_calls"]), ("Web searches", r["search_count"]),
                   ("Files created", len(files))])
    if r["error"]:
        st.error(f"**The run stopped with an error**, as it would in the notebook:\n\n`{r['error']}`\n\n"
                 "Everything the earlier nodes produced is still shown below.")
    tabs = st.tabs(["Lead decision", "Consulting report", "Frontend handoff", "Generated files", "Landing page",
                    "Final handoff", "Run log"])
    with tabs[0]:
        st.markdown("The lead agent made **one** model call and returned a `LeadDecision`. "
                    "`route_after_lead` then read the state and chose the next node.")
        st.code(json.dumps(decision, indent=2, ensure_ascii=False), language="json")
        if decision:
            st.markdown("`is_complex=True`, so no `final_answer` was written and the router returned "
                        "`\"consulting_specialist\"`." if decision.get("is_complex") else
                        "`is_complex=False`: the lead wrote `final_answer` itself and the router returned `END`.")
    with tabs[1]:
        if report:
            st.caption(f"Written by the consulting specialist from its own {sum(1 for s in r['searches'] if s['by'] == 'consulting specialist')} "
                       f"search(es), with the consulting skill as system context. {len(report):,} characters.")
            with st.container(border=True, height=520):
                st.markdown(report)
            with st.expander("The consulting specialist's searches and sources"):
                show_sources([s for s in r["searches"] if s["by"] == "consulting specialist"])
        else:
            st.caption("No consulting report: the specialist pipeline did not run (or did not get this far).")
    with tabs[2]:
        if handoff:
            prompt_text = r.get("frontend_prompt", "")
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                st.markdown(f"**What crossed to the frontend specialist** ({len(handoff):,} characters)")
                st.code(handoff, language="json")
                st.markdown("Plus the original request, and **its own** landing-page UX research:")
                show_sources([s for s in r["searches"] if s["by"] == "frontend specialist"])
            with col_b:
                st.markdown(f"**What did not cross** ({len(report):,} characters)")
                st.markdown("- the consulting report and its section structure\n"
                            "- the market signals and competitor moves\n"
                            "- the consulting specialist's search findings and references\n"
                            "- the consulting skill")
                if prompt_text and report:
                    if report not in prompt_text and report[:200] not in prompt_text:
                        st.success(f"Checked: the frontend specialist's prompt is {len(prompt_text):,} characters "
                                   f"and the consulting report is not in it.")
                    else:
                        st.warning("The consulting report appears in the frontend specialist's prompt.")
                st.markdown("`build_frontend_handoff` extracts a `FrontendHandoff` from the report with one "
                            "structured-output call. Only audience, value proposition, pain points, trust "
                            "requirements, CTAs and UX notes flow across.")
            with st.expander("Everything the frontend specialist was given (its full prompt)"):
                st.code(prompt_text, language="markdown")
            with st.expander("What the frontend agent did with it (tool calls)"):
                ui.show_messages(r.get("frontend_messages", [])[1:], limit=600)
        else:
            st.caption("No handoff: the frontend specialist did not run.")
    with tabs[3]:
        if files:
            st.caption("Written by the frontend specialist with `write_project_file`. They exist only in memory, "
                       "for this run.")
            for name in sorted(files):
                with st.expander(f"{name} · {len(files[name].encode('utf-8')):,} bytes"):
                    st.code(files[name], language=language_of(name))
        else:
            st.caption("No files were created.")
        if state.get("frontend_summary"):
            st.markdown("**The frontend specialist's build summary**")
            st.markdown(state["frontend_summary"])
    with tabs[4]:
        preview = ma.inline_preview(files)
        if preview:
            st.caption("The generated `index.html` with its CSS and JS inlined, shown in a sandboxed frame: its "
                       "scripts cannot reach this app and it cannot load anything from the network. "
                       "It is model-written, so read it as a first draft.")
            components.html(ma.sandboxed_preview(preview), height=720, scrolling=False)
        else:
            st.caption("There is no `index.html` to show.")
    with tabs[5]:
        if state.get("final_answer"):
            st.caption("Written by the synthesizer from the report, the handoff and the build summary." if report
                       else "Written by the lead agent directly.")
            with st.container(border=True):
                st.markdown(state["final_answer"])
    with tabs[6]:
        st.code("\n".join(r["log"]), language="text")
    st.markdown(
        "Every specialist left an output you can read on its own: a routing decision, a report, a handoff, files, "
        "a summary. If the landing page is off, check the handoff first. If the handoff is off, check the report."
    )

# ---------------------------------------------------------------- ⑤ compare
ui.step(5, "Compare: what did the team cost, and what did it buy?", "Change")
if "single" in lab and "multi" in lab:
    s, m = lab["single"], lab["multi"]
    st.dataframe(pd.DataFrame({
        "": ["Time", "Model calls", "Web searches", "Deliverables", "Intermediate work you can inspect"],
        "Single agent": [
            f"{s['seconds']} s", str(s["model_calls"]), str(s["search_count"]), "one strategy brief",
            "the message list: tool calls and search results",
        ],
        "Hierarchical team": [
            f"{m['seconds']} s", str(m["model_calls"]), str(m["search_count"]),
            f"consulting report, {len(m['files'])} frontend file(s), final handoff",
            "lead decision, search queries, report, frontend handoff, UX research, files, build summary",
        ],
    }), hide_index=True, width="stretch")
    st.markdown(
        "The two requests are not identical: the team was also asked for a landing page. That is part of the point. "
        "The single agent has no tools to build one, and adding them would put even more into one prompt. "
        "The team pays for its extra reach with more calls, more time and more orchestration code."
    )
    ui.note("Each web search is itself one model call with a search tool. It is counted under searches, not model calls.")
else:
    st.info("Run step ② and step ④ to see the comparison here.")

st.markdown(
    "**Now change the request.** A hierarchy should not send everything through the specialists. Send the team a "
    "simple prompt and watch what the lead agent does. Predict first: how many model calls, how many searches?"
)
if lab.pop("apply_simple_solution", False):      # set by "Use this" in the hint ladder
    ss[f"{LAB}_simple_prompt"] = ma.SIMPLE_PROMPT
ss.setdefault(f"{LAB}_simple_prompt", ma.SIMPLE_PROMPT)
simple_prompt = st.text_input("A simple request for the team", key=f"{LAB}_simple_prompt")
if st.button("Send it to the lead agent", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_simple"):
    with ui.run_guard("The run"):
        lab["simple"] = run_multi_live(simple_prompt, "Running the team on your simple request…")
        ui.progress_done(LAB, "simple")
if "simple" in lab:
    r = lab["simple"]
    decision = r["state"].get("lead_decision") or {}
    st.markdown(f"**Path through the graph:** {path_text(r['path'], finished=not r['error'])}")
    ui.metric_row([("Seconds", r["seconds"]), ("Model calls", r["model_calls"]), ("Web searches", r["search_count"]),
                   ("Files created", len(r["files"]))])
    if r["error"]:
        st.error(f"**The run stopped with an error:**\n\n`{r['error']}`")
    st.code(json.dumps(decision, indent=2, ensure_ascii=False), language="json")
    if r["path"] == ["lead"]:
        st.success("The lead agent answered directly. It set `final_answer`, `route_after_lead` returned `END`, and no "
                   "specialist ran. Delegation is a decision, not a default.")
    elif not r["error"]:
        st.warning("The lead agent judged this request complex and used the whole pipeline. Try something shorter, "
                   "or open the hints.")
ui.hint_ladder(
    f"{LAB}_simple",
    label="Not sure what to send? Hints",
    hints=[
        "The lead agent's prompt says: *If the request is simple, answer directly.* Think of a request that needs "
        "no research, no report and no landing page.",
        "A definition or a one-line factual question works well. Avoid words like *research*, *report*, *build* or "
        "*launch*: they describe exactly the work the specialists exist for.",
        "Ask for one sentence. For example a definition of something from this lab.",
    ],
    solution=ma.SIMPLE_PROMPT,
    solution_lang="text",
    on_use=lambda: lab.__setitem__("apply_simple_solution", True),
)

# ---------------------------------------------------------------- ⑥ check yourself
ui.step(6, "Check yourself and discuss", "Check")
ui.check_yourself([
    ("Before your edit in step ③, LangGraph refused to compile the graph. With only `add_edge(START, \"lead\")` added "
     "it compiles. What would that graph do?",
     "It would run the lead agent and stop. The lead has no outgoing edge, so the run ends there, and the three other "
     "nodes are never reached. LangGraph does not complain about unreachable nodes. The **conditional edge** is what "
     "turns the lead from a dead end into a router: `route_after_lead` returns `END` or `\"consulting_specialist\"`, "
     "and the path map sends the run there."),
    ("For the simple prompt the specialists never ran. Who decided that: the model or the graph?",
     "Both, with separate jobs. The **model** filled in a `LeadDecision` (`is_complex=False` and a `direct_answer`). "
     "The **node** wrote that answer into `final_answer`. The **router** only reads state: `final_answer` is set, so "
     "it returns `END`. The model judges, the graph acts on it. That is the same split as in session 1."),
    ("The frontend specialist never saw the consulting report. What did it get, and why is that a good idea?",
     "A compact `FrontendHandoff` (product name, audience, value proposition, pain points, trust requirements, CTAs, "
     "UX notes), the original request, and its own landing-page UX research. If it got the whole report, it would "
     "tend to turn report sections into website sections. A narrow handoff keeps the two tasks related but distinct, "
     "keeps the prompt small, and gives you one small object to check when the page is wrong."),
    ("The team needed several times the model calls and the time of the single agent. When is that worth it?",
     "When the task is broad enough that one prompt cannot do it well, when different parts need different skills or "
     "tools, or when you must be able to see where quality breaks down. For short or well-bounded tasks the single "
     "agent is simpler, cheaper and faster. Rule of thumb from the notebook: start with one agent, then split "
     "responsibilities only when the task complexity justifies it."),
    ("The landing page looks wrong. Where do you look first in the team, and where in the single agent?",
     "In the team: the files, then the frontend handoff, then the report. Each is a separate output of a separate "
     "node, so you can find the first one that is wrong. In the single agent there is one message list and one "
     "final answer: planning, research and writing happened inside the same calls."),
    ("The notebook's frontend agent also has a `python_repl_tool`. Why does the lab leave it out?",
     "That tool executes whatever Python the model writes, on the machine that runs the agent. In your own Colab "
     "session that is your risk to take. On a shared server it would let a model, or a prompt injected through a "
     "search result, run code next to everyone else's session. The file tools are limited for the same reason: "
     "in memory, few files, small files. Day 2, session 5 comes back to this."),
])
st.markdown("#### Discuss: optional extensions")
st.markdown("These are the notebook's optional extensions. For each one, decide where it goes in the graph and what "
            "it changes in state before you open the note.")
for extension, thought in [
    ("Add a reviewer agent after the synthesizer.",
     "A new node between `synthesizer` and `END`. Decide what it may do: only comment, or send the run back to a "
     "specialist? A loop back needs a conditional edge and a bound on the number of rounds."),
    ("Add a guardrail that skips web research for obviously simple prompts.",
     "The lead agent already does a version of this with `is_complex`. A guardrail before the lead could be plain "
     "code (length, keywords) and cost no model call. Ask what happens when it is wrong in each direction."),
    ("Split the consulting step into separate market and user-insight nodes.",
     "Two narrower specialists, each with its own searches, and two new state keys. They do not depend on each "
     "other, so they could run in parallel. The report writer then becomes a third step that merges them."),
    ("Turn the frontend brief into a real wireframe or landing-page prototype in a follow-up notebook.",
     "The `FrontendHandoff` is already a contract. Anything that accepts that schema can replace the frontend "
     "specialist without touching the rest of the graph."),
]:
    st.markdown(f"**{extension}**")
    with st.expander("One way to think about it"):
        st.markdown(thought)

ui.takeaway(
    "<b>A team is a graph of narrow responsibilities with explicit handoffs.</b> The lead agent decides whether to "
    "delegate, each specialist works from its own prompt, skill and research, and you choose what crosses between "
    "them. That buys inspectable intermediate work and costs more calls, more time and more design decisions. "
    "Start with one agent and split only when the task justifies it."
)
