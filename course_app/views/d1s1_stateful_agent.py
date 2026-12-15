import json
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from core import code_input, llm, websearch
from core import system_map as sm
from core import ui
from labs import stateful_agent as sa

LAB = "d1s1_stateful_agent"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

ui.page_header(
    day=1, session=1,
    title="A stateful agent with one tool",
    subtitle=(
        "A plain LLM call forgets everything once it returns. An **agent** keeps **state** across turns and "
        "follows an **explicit control loop**: the model decides, a tool acts, the result goes back to the model. "
        "Here you run the smallest version of that pattern in LangGraph, then change it and watch what happens."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_1_HANDS_ON_SESSION_1_langgraph_web_search.ipynb",
)
sm.where_this_fits(
    "d1s1",
    responsible="the agent loop itself: what is in state, which node runs next, and when the run ends.",
    builds_on="nothing yet. This is the base every later session adds to.",
    breaks_without="is a single prompt with no memory of its own turns, and tool calls nobody routes or bounds.",
)
ui.task_card(
    task="Decompose a given small task and implement it as a LangGraph workflow with state and one tool.",
    todos=[
        "**① Read the pattern:** state, one tool, two nodes and the edges between them.",
        "**② Run turn 1:** the agent searches the web once and answers. Follow its path through the graph.",
        "**③ Run turn 2:** a follow-up in the same thread, then in a new thread. See what state buys you.",
        "**④ TODO, tune the tool:** restrict the search to domains or a location and compare the sources.",
        "**⑤ Change the wiring:** remove the loop's exit and watch the run spiral until the limit stops it.",
        "**⑥ Check yourself.**",
    ],
    why=(
        "Every agent in this bootcamp, however large, is this loop with more around it.\n"
        "- **State** is the single source of truth: here a list of messages that each node appends to.\n"
        "- **Tools are transitions:** the model doesn't search, it *asks* for a search; a node executes it.\n"
        "- **Control flow is explicit:** a router decides after every model call whether to act again or stop. "
        "That is what makes the agent debuggable, and what keeps a loop from running away.\n"
        "- **A checkpointer + `thread_id`** turn the loop into a conversation that survives between calls."
    ),
    remember="An agent is a state machine: state is the source of truth, tools are transitions, and the edges decide "
             "what happens next, including when to stop.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def default_wiring() -> code_input.Wiring:
    return code_input.parse_graph_wiring(sa.DEFAULT_WIRING, sa.NODE_FUNCTIONS, sa.ROUTERS).value


def build(tool_spec=None, wiring=None):
    return sa.build_app(llm.chat_model(), sa.make_search_tool(llm.budget(), tool_spec), wiring or default_wiring())


def run_live(app, thread_id: str, text: str, label: str) -> dict:
    """Run one turn with live node-by-node progress."""
    with st.status(label, expanded=True) as status:
        def on_step(n, node):
            status.write(f"step {n}: `{node}`" + ("  (model call)" if node == "llm" else "  (web search)"))
        result = sa.run_turn(app, thread_id, text, on_step=on_step)
        if result["spiralled"]:
            status.update(label=f"Stopped by the recursion limit after {len(result['steps'])} steps", state="error")
        else:
            status.update(label=f"Done in {len(result['steps'])} steps", state="complete", expanded=False)
    return result


def path_of(result: dict) -> str:
    nodes = [node for node, _ in result["steps"]]
    tail = "…  (no END reached)" if result["spiralled"] else "END"
    return " → ".join(["START", *[f"`{n}`" for n in nodes], tail])


def show_result(result: dict, show_sources: bool = True) -> None:
    counts = sa.count_nodes(result["steps"])
    st.markdown(f"**Path through the graph:** {path_of(result)}")
    ui.metric_row([("Graph steps", len(result["steps"])), ("Model calls", counts.get("llm", 0)),
                   ("Web searches", counts.get("tools", 0)), ("Messages in thread", result["messages_in_thread"])])
    if result["final"]:
        with st.container(border=True):
            st.markdown(result["final"])
    sources = sa.sources_of(result["steps"])
    if show_sources and sources:
        with st.expander(f"Sources the tool returned ({len(sources)})"):
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['url']})")
    with st.expander("Every message this turn added to state"):
        for node, messages in result["steps"]:
            st.caption(f"node `{node}`")
            ui.show_messages(messages)


def domains_of(result: dict) -> list[str]:
    return sorted({urlparse(s["url"]).netloc.removeprefix("www.") for s in sa.sources_of(result["steps"])})


# ---------------------------------------------------------------- ① read
ui.step(1, "The pattern: state, one tool, an explicit loop", "Read")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "- **State** `AgentState` holds one thing: the list of `messages`. `add_messages` means every node "
        "*appends* to it instead of replacing it.\n"
        "- **`llm` node:** calls the model with the whole message list. The model either answers or asks for the tool.\n"
        "- **`tools` node:** runs the one tool, `web_search`, and appends its result as a message.\n"
        "- **Router** `route_after_llm`: tool call pending → go to `tools`, otherwise → `END`.\n"
        "- **`tools → llm`:** the result always goes back to the model, which closes the loop."
    )
with right:
    ui.show_graph(default_wiring())
    st.caption("Solid arrow: always taken. Dashed arrow: chosen by the router after each model call.")
ui.code_panel("The state", sa.AgentState, "One key. The annotation tells LangGraph how updates are merged: append, don't overwrite.")
ui.code_panel("The one tool", [sa.make_search_tool, websearch.run_search, websearch.search_tool_spec],
              "The model sees only the name, the docstring and the `query` argument. What happens inside is ordinary Python.")
ui.code_panel("Nodes, router and graph", [sa.route_after_llm, sa.build_app],
              "`build_app` adds the nodes and edges below, then compiles with a `MemorySaver` checkpointer.")
ui.code_panel("The wiring, as in the notebook", sa.DEFAULT_WIRING)
ui.note("The notebook's tool calls OpenAI's Responses API `web_search`. The lab runs the same search through "
        "OpenRouter so it works on one key; the graph around it is identical.")

# ---------------------------------------------------------------- ② turn 1
ui.step(2, "Run turn 1: one search, then an answer", "Run",
        "The agent gets a task that needs fresh information. Before you run it, predict the path through the graph.")
turn1 = st.text_area("Turn 1 (user message)", sa.TURN_1, height=110, key=f"{LAB}_turn1")
if st.button("Run turn 1", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run1"):
    with ui.run_guard("Turn 1"):
        lab["app"] = build()          # a fresh graph and checkpointer: the thread starts empty
        lab["thread"] = "hands-on-web-search"
        for stale in ("r2_same", "r2_new"):
            lab.pop(stale, None)
        lab["r1"] = run_live(lab["app"], lab["thread"], turn1, "Running turn 1…")
        ui.progress_done(LAB, "turn1")
if "r1" in lab:
    show_result(lab["r1"])
    st.markdown(
        "`llm → tools → llm`: the first model call produced a **tool call**, not an answer. The router sent the run "
        "to `tools`, the result was appended to state, and the second model call wrote the answer from it."
    )

# ---------------------------------------------------------------- ③ turn 2
ui.step(3, "Run turn 2: what state buys you", "Run",
        "The follow-up says *“rewrite the findings”* without repeating them. It only works if the agent still has turn 1.")
turn2 = st.text_input("Turn 2 (user message)", sa.TURN_2, key=f"{LAB}_turn2")
ready = "r1" in lab and not lab["r1"]["spiralled"]
if not ready:
    st.info("Run turn 1 first.")
col_a, col_b = st.columns(2, gap="large")
with col_a:
    st.markdown("**Same `thread_id`**")
    if st.button("Run turn 2 in the same thread", type="primary", disabled=not ready, key=f"{LAB}_run2a"):
        with ui.run_guard("Turn 2"):
            lab["r2_same"] = run_live(lab["app"], lab["thread"], turn2, "Running turn 2 in the same thread…")
            ui.progress_done(LAB, "turn2")
    if "r2_same" in lab:
        show_result(lab["r2_same"], show_sources=False)
with col_b:
    st.markdown("**New `thread_id`**")
    if st.button("Run turn 2 in a new thread", disabled=not ready, key=f"{LAB}_run2b"):
        with ui.run_guard("Turn 2"):
            lab["r2_new"] = run_live(lab["app"], "a-brand-new-thread", turn2, "Running turn 2 in a new thread…")
            ui.progress_done(LAB, "turn2_new")
    if "r2_new" in lab:
        show_result(lab["r2_new"], show_sources=False)
if "r2_same" in lab and "r2_new" in lab:
    st.markdown(
        "Same graph, same model, same question. The only difference is the `thread_id`: the checkpointer loads the "
        "saved messages for that thread before the first node runs. A new thread starts from an empty list."
    )
if ready:
    with st.expander("Inspect the saved state of the thread (`app.get_state(config)`)"):
        snapshot = lab["app"].get_state(sa.thread_config(lab["thread"]))
        messages = snapshot.values.get("messages", [])
        st.caption(f"thread_id = `{lab['thread']}` · {len(messages)} messages · next node: `{snapshot.next or 'none (run finished)'}`")
        ui.show_messages(messages, limit=500)

# ---------------------------------------------------------------- ④ TODO: tune the tool
ui.step(4, "Tune the tool without changing the architecture", "TODO",
        "The notebook's TODO: keep the one-tool design, but change how the search behaves. Pick the settings; "
        "the code on the right is what you would write in the notebook.")

DOMAIN_PRESETS = ["arxiv.org", "wikipedia.org", "openai.com", "anthropic.com", "reuters.com", "techcrunch.com",
                  "theverge.com", "nature.com"]
LOCATIONS = {
    "No location": None,
    "New York, US": {"country": "US", "city": "New York", "region": "New York"},
    "London, GB": {"country": "GB", "city": "London"},
    "Berlin, DE": {"country": "DE", "city": "Berlin"},
    "Bengaluru, IN": {"country": "IN", "city": "Bengaluru"},
    "Tokyo, JP": {"country": "JP", "city": "Tokyo"},
    "São Paulo, BR": {"country": "BR", "city": "São Paulo"},
}
QUESTIONS = {
    "The turn 1 task (latest AI-agent news)": sa.TURN_1,
    "A location question (local tech events)": "Use one web search to find 3 tech or AI events happening near me "
                                               "this month. Give name, date, place and the source URL.",
}
if lab.pop("apply_tool_solution", False):      # set by "Use this" in the hint ladder
    ss[f"{LAB}_domains"] = ["arxiv.org", "wikipedia.org"]
    ss[f"{LAB}_location"] = "No location"
    ss[f"{LAB}_max"] = 3

left, right = st.columns([1, 1.1], gap="large")
with left:
    domains = st.multiselect("Allowed domains (leave empty for the whole web)", DOMAIN_PRESETS, key=f"{LAB}_domains",
                             accept_new_options=True, help="Type your own domain and press Enter to add it.")
    location = st.selectbox("Search as if from", list(LOCATIONS), key=f"{LAB}_location")
    max_results = st.slider("Results per search", 1, websearch.MAX_RESULTS_CAP, 3, key=f"{LAB}_max")
    question_label = st.selectbox("Question to ask", list(QUESTIONS), key=f"{LAB}_question")
spec = websearch.search_tool_spec([d.strip().lower() for d in domains if d.strip()], LOCATIONS[location], max_results)
with right:
    st.markdown("**Your tool configuration**")
    st.code("tools=[" + json.dumps(spec, indent=4, ensure_ascii=False) + "]", language="python")
    st.caption("In the notebook (OpenAI Responses API) the same idea reads "
               '`tools=[{"type": "web_search", "filters": {"allowed_domains": [...]}}]` and '
               '`user_location={"type": "approximate", ...}`.')
changed = bool(domains) or LOCATIONS[location] is not None
ui.hint_ladder(
    f"{LAB}_tool",
    label="Not sure what to pick? Hints",
    hints=[
        "The agent, the graph and the prompt stay exactly as they are. Only the tool's *configuration* changes, "
        "which is the point: behaviour can change a lot without touching the architecture.",
        "Start with one setting. **Allowed domains** is the clearest: pick two sites and the search may only "
        "return pages from them. Then run and look at the source list.",
        "Pick `arxiv.org` and `wikipedia.org`, leave the location empty, keep 3 results, and ask the turn 1 task. "
        "Expect fewer news sites and more reference pages in the sources.",
    ],
    solution='tools=[{"type": "openrouter:web_search",\n        "parameters": {"max_results": 3, "allowed_domains": ["arxiv.org", "wikipedia.org"]}}]',
    on_use=lambda: lab.__setitem__("apply_tool_solution", True),
)
if st.button("Run with this search configuration", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_tuned"):
    with ui.run_guard("The tuned run"):
        tuned_app = build(tool_spec=spec)
        lab["tuned"] = run_live(tuned_app, "tuned-search", QUESTIONS[question_label], "Running with your configuration…")
        lab["tuned_spec"] = spec
        ui.progress_done(LAB, "tuned")
if not changed:
    st.caption("Nothing is changed yet: this would run the same search as turn 1.")
if "tuned" in lab:
    show_result(lab["tuned"])
    allowed = lab["tuned_spec"]["parameters"].get("allowed_domains")
    got = domains_of(lab["tuned"])
    if allowed and got:
        outside = [d for d in got if not any(d == a or d.endswith("." + a) for a in allowed)]
        if outside:
            st.warning(f"Sources outside your allowed domains: {', '.join(outside)}. Check the configuration above.")
        else:
            st.success(f"Every source comes from your allowed domains: {', '.join(got)}.")
    if "r1" in lab:
        st.markdown("**Source domains, before and after**")
        base = domains_of(lab["r1"])
        rows = max(len(base), len(got), 1)
        st.dataframe(pd.DataFrame({
            "Turn 1 (default search)": base + [""] * (rows - len(base)),
            "Your configuration": got + [""] * (rows - len(got)),
        }), hide_index=True, width="stretch")

# ---------------------------------------------------------------- ⑤ change the wiring
ui.step(5, "Change the wiring: what keeps the loop from spiralling?", "Change",
        "This is the graph from step ①. The dashed edge with `END` is the loop's only exit. "
        "**Break it on purpose**: for example replace the `add_conditional_edges` line with "
        '`workflow.add_edge("llm", "tools")`, or send `END` back to `"llm"` in the path map. Then run it.')
WIRING_KEY = f"{LAB}_wiring"
left, right = st.columns([1.15, 1], gap="large")
with left:
    wiring_text = code_input.editor(sa.DEFAULT_WIRING, WIRING_KEY, lines=(7, 14))
parsed = code_input.parse_graph_wiring(wiring_text, sa.NODE_FUNCTIONS, sa.ROUTERS)
with right:
    if parsed.ok:
        ui.show_graph(parsed.value, visited=[n for n, _ in lab.get("wired", {}).get("steps", [])]
                      if lab.get("wired_text") == wiring_text else ())
        exits = code_input.END in parsed.value.targets("llm") | parsed.value.targets("tools")
        st.caption("This graph can reach `END`." if exits else ":material/warning: Nothing in this graph leads to `END`.")
ui.editor_feedback(parsed)
col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Run this graph", type="primary", icon=":material/play_arrow:", disabled=not parsed.ok,
                 key=f"{LAB}_run_wired"):
        with ui.run_guard("The run"):
            try:
                wired_app = build(wiring=parsed.value)
            except ValueError as e:
                st.error(f"**LangGraph refused to compile this graph:**\n\n`{e}`")
            else:
                lab["wired"] = run_live(wired_app, "wiring-experiment",
                                        "What is the capital of France? Answer in one word.", "Running your graph…")
                lab["wired_text"] = wiring_text
                ui.progress_done(LAB, "wiring")
with col2:
    ui.reset_button(WIRING_KEY, sa.DEFAULT_WIRING)
st.caption(f"The question is trivial on purpose (*“What is the capital of France?”*). "
           f"The run is capped at `recursion_limit={sa.RECURSION_LIMIT}`, as in the notebook.")
if "wired" in lab:
    result = lab["wired"]
    if result["spiralled"]:
        counts = sa.count_nodes(result["steps"])
        st.error(
            f"**The loop spiralled.** `{result['error']}`\n\n"
            f"Path: {path_of(result)}\n\n"
            f"That was {counts.get('llm', 0)} model call(s) and {counts.get('tools', 0)} tool step(s) for a one-word "
            f"question, and it only stopped because of the limit. Without `recursion_limit` it would keep going "
            f"and keep spending."
        )
        with st.expander("What the agent kept doing"):
            for node, messages in result["steps"]:
                st.caption(f"node `{node}`")
                ui.show_messages(messages, limit=300)
    else:
        st.success(f"The run ended on its own. Path: {path_of(result)}")
        if result["final"]:
            st.markdown(f"> {result['final'][:400]}")
ui.hint_ladder(
    f"{LAB}_wiring",
    hints=[
        "A loop needs an exit. In this graph the only way out is the router: after each model call "
        "`route_after_llm` returns either `\"tools\"` or `END`.",
        "The path map `{\"tools\": \"tools\", END: END}` translates what the router returns into the next node. "
        "If `END` never appears as a *target*, no run can finish.",
        "To restore the working graph you need three edges: `START → llm`, the conditional edge from `llm` "
        "with `END: END` in its path map, and `tools → llm`.",
    ],
    solution=sa.DEFAULT_WIRING,
    editor_key=WIRING_KEY,
    label="Want the working graph back? Hints",
)

# ---------------------------------------------------------------- ⑥ check yourself
ui.check_yourself([
    ("In turn 1 the model was called twice. Why not once?",
     "The first call can't answer: it has no fresh information. It returns a **tool call**. The router sends the run to "
     "`tools`, the result is appended to state, and only the second call can write the answer. "
     "One tool use always costs at least two model calls."),
    ("Turn 2 in the same thread made no search. What stopped it?",
     "Nothing in the graph: the router would have allowed it. The model didn't ask for the tool because everything it "
     "needed was already in state (and the user said *no new search*). Whether to act is the model's decision; "
     "whether it *may*, and what happens next, is the graph's."),
    ("Turn 2 in a new thread: what did the agent do, and why?",
     "It had nothing to rewrite, so it asked for the findings or made something generic. State lives per `thread_id` "
     "in the checkpointer. A new id is a new, empty conversation, even though graph and model are the same."),
    ("You restricted the search to a few domains. What changed, and what didn't?",
     "The sources changed (and with them the answer). The graph, the state, the prompt and the number of steps "
     "didn't. Tools are where an agent touches the world, so their configuration is a strong and cheap control."),
    ("Your broken graph was stopped after 6 steps. What would stop it in production?",
     "Only what you put there: `recursion_limit`, a step or cost budget, a timeout. The model won't stop a loop the "
     "graph forces it through. **Every loop needs an explicit exit and an explicit bound.** "
     "Session 3 adds a third option: a human."),
])
ui.takeaway(
    "<b>An agent is a state machine.</b> State is the source of truth, tools are transitions, and the edges, "
    "not the model, decide what happens next and when the run ends. Everything else in this bootcamp is built "
    "around this loop."
)
