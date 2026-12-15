import json

import pandas as pd
import streamlit as st

from core import code_input, llm, websearch
from core import system_map as sm
from core import ui
from labs import planner_judge as pj

LAB = "d1s2_planner_judge"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session
runs = lab.setdefault("runs", {})     # "single" / "focused" / "broad" -> result of the last run

VARIANTS = {"single": "Single LLM", "focused": "Planner focused", "broad": "Planner broad"}

ui.page_header(
    day=1, session=2,
    title="Single agent vs planner + judge",
    subtitle=(
        "One model call can plan a blog post. So can a small workflow that **proposes** three options, lets a "
        "stronger **judge** pick one, **researches** it on the web and then **drafts**. Here you run both on the "
        "same topic and compare what the extra structure and the extra compute buy you, and what they cost."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_1_HANDS_ON_SESSION_2_ToT.ipynb",
)
sm.where_this_fits(
    "d1s2",
    responsible="how much thinking is spent on a task before the agent commits: branching into options, "
                "judging them, and gathering evidence for the one that was chosen.",
    builds_on="the state and explicit control flow from session 1. The planner is the same kind of graph, "
              "with four nodes in a row instead of a loop.",
    breaks_without="acts on the first idea the model has, with nothing that checks it before later steps build on it.",
)
ui.task_card(
    task="Compare a simple single agent to a planner; judge setup and observe how structured reasoning and "
         "test-time compute affect the quality of the outcome",
    todos=[
        "**① Read the workflow:** four stages, four roles, two model sizes.",
        "**② Pick the topic:** the one thing you change in this lab.",
        "**③ Run the single-LLM baseline:** one call, no hand-offs.",
        "**④ Run the focused planner:** propose, judge, 1 to 2 searches, draft.",
        "**⑤ Run the broad planner:** the same graph with a wider research step.",
        "**⑥ Compare:** time, model calls, searches and the three drafts side by side.",
        "**⑦ Inspect the hand-offs:** what each stage passed to the next.",
        "**⑧ Check yourself.**",
    ],
    why=(
        "Clear role separation improves quality and transparency. Generation, evaluation, research and writing "
        "are handled by different prompts and sometimes different models.\n"
        "- **Structured outputs** reduce ambiguity and make routing trivial: the judge returns an index, not an essay.\n"
        "- **Tool use is explicit and observable**, which makes the process auditable.\n"
        "- **Test-time compute is a dial:** every extra stage and every extra search costs latency and tokens. "
        "You should be able to say what you got for it."
    ),
    remember="Structure and extra compute are things you buy per task. A planner with a judge gives you checked "
             "decisions and visible hand-offs; you pay for them in model calls and seconds.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def role_models() -> dict:
    """Small generator, stronger judge, small researcher, small writer. Created here, on the main thread."""
    return {
        "gen": llm.chat_model(llm.MODEL_SMALL, max_tokens=2500),
        "judge": llm.chat_model(llm.MODEL_DEFAULT, max_tokens=1200),
        "research": llm.chat_model(llm.MODEL_SMALL, max_tokens=1500),
        "writer": llm.chat_model(llm.MODEL_SMALL, max_tokens=1500),
    }


def run_planner_live(label: str, topic: str) -> dict:
    """Run one planner variant with live node-by-node progress."""
    with st.status(f"Running the {label} planner…", expanded=True) as status:
        def on_step(node, seconds):
            status.write(f"`{node}` done in {seconds:.1f} s  ({pj.NODE_ROLE[node]})")
        result = pj.run_planner(role_models(), llm.budget(), topic, label, on_step=on_step)
        status.update(label=f"Done in {result['elapsed']:.1f} s", state="complete", expanded=False)
    return result


def show_draft(result: dict) -> None:
    with st.container(border=True):
        st.markdown(result["draft"] or "*(no draft)*")


def show_run(result: dict) -> None:
    ui.metric_row([("Seconds", f"{result['elapsed']:.1f}"), ("Model calls", result["llm_calls"]),
                   ("Web searches", len(result["searches"])), ("Hand-offs", result["handoffs"])])
    if result["topic"] != topic:
        st.caption(":material/warning: This result is for an earlier topic. Run it again to compare like with like.")
    if result["trace"]:
        st.markdown("**Path through the graph:** START → " +
                    " → ".join(f"`{t['node']}` ({t['seconds']:.1f} s)" for t in result["trace"]) + " → END")
    if result["searches"]:
        with st.expander(f"Searches the researcher ran ({len(result['searches'])})"):
            for s in result["searches"]:
                st.markdown(f"**{s['query']}**")
                if s["error"]:
                    st.caption(f"This search failed and returned no results: `{s['error']}`")
                for src in s["sources"]:
                    st.markdown(f"- [{src['title']}]({src['url']})")
    show_draft(result)


def pretty(text: str) -> tuple[str, str]:
    """Pretty-print a hand-off if it is JSON. Returns (text, language)."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").removeprefix("json").strip()
    try:
        return json.dumps(json.loads(stripped), indent=2, ensure_ascii=False), "json"
    except ValueError:
        return text, "markdown"


def show_handoffs(result: dict) -> None:
    """The notebook's `_show_handoffs`: what was handed from one stage to the next."""
    final_state = result["final_state"]
    picked = pj.chosen_option(final_state)
    if picked:
        st.markdown(f"The judge picked **option {picked[0]}**: *{picked[1]['title']}*")
    for title, content in pj.handoffs(final_state):
        with st.expander(f"{title}  ·  {len(content):,} chars"):
            text, lang = pretty(content)
            if lang == "json":
                st.code(text, language="json")
            else:
                st.markdown(text)


# ---------------------------------------------------------------- ① read
ui.step(1, "The workflow: four stages, four roles", "Read")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "1. **propose** generates three creative options with structured output.\n"
        "2. **reflect** critiques and selects the best option with a stronger judge.\n"
        "3. **research** uses web search to collect sources and synthesize JSON.\n"
        "4. **draft** produces a final outline and intro for the chosen plan.\n\n"
        "The **single-LLM baseline** gets the same writing task in one prompt, with no planning, "
        "no judging and no research."
    )
with right:
    ui.show_graph(code_input.parse_graph_wiring(pj.WIRING, pj.NODE_FUNCTIONS, []).value)
    st.caption("A linear graph: every arrow is a hand-off written into state.")
st.dataframe(pd.DataFrame([
    {"Role": "baseline (single shot)", "Node": "none", "Model": llm.MODEL_SMALL, "Output": "free text"},
    {"Role": "generator (creative, cheaper)", "Node": "propose", "Model": llm.MODEL_SMALL, "Output": "OptionsPayload: exactly 3 options"},
    {"Role": "judge (stricter)", "Node": "reflect", "Model": llm.MODEL_DEFAULT, "Output": "ChoicePayload: index 0..2 + rationale"},
    {"Role": "researcher (tool bound)", "Node": "research", "Model": llm.MODEL_SMALL, "Output": "Queries, then sources as JSON"},
    {"Role": "writer", "Node": "draft", "Model": llm.MODEL_SMALL, "Output": "title, audience, outline, intro"},
]), hide_index=True, width="stretch")
ui.code_panel("Structured payloads and state", [pj.Option, pj.OptionsPayload, pj.ChoicePayload, pj.Queries,
                                               pj.BroadQueries, pj.BlogState],
              "`with_structured_output(OptionsPayload)` forces three options with consistent fields. "
              "The state accumulates messages, option and choice JSON, synthesized sources and the final draft.")
ui.code_panel("The single-LLM baseline", pj.run_single_llm, "One prompt, one call.")
ui.code_panel("The four nodes (and the broad research variant)", pj.make_nodes,
              "The code clamps the judge's index defensively. `research_with_tools` and `research_with_tools_broad` "
              "are the only difference between the two planner runs.")
ui.code_panel("Graph wiring and the run loop", [pj.build_planner_app, pj.run_planner])
ui.code_panel("The tool: internet_search", [pj.make_internet_search, websearch.run_search])
ui.note(
    "Differences from the notebook: models run through OpenRouter "
    f"(`{llm.MODEL_SMALL}` for baseline, generator, researcher and writer, `{llm.MODEL_DEFAULT}` for the judge) "
    "and no temperatures are set. `internet_search` uses OpenRouter's web search instead of the OpenAI Responses "
    f"API. Searches are capped: focused at {pj.MAX_SEARCHES['focused']}, broad at {pj.MAX_SEARCHES['broad']} "
    "(the notebook's broad run does 3 to 5)."
)

# ---------------------------------------------------------------- ② topic
ui.step(2, "Pick the topic", "Change",
        "All three variants get the same topic. Start with the notebook's. Later, change it and run the "
        "variants again to see whether the pattern holds.")
TOPIC_KEY = f"{LAB}_topic"
if lab.pop("apply_topic", False):          # set by "Use this" in the hint ladder
    ss[TOPIC_KEY] = pj.ALT_TOPIC
if st.button("Reset to the notebook's topic", key=f"{LAB}_reset_topic", icon=":material/restart_alt:"):
    ss[TOPIC_KEY] = pj.TOPIC
ss.setdefault(TOPIC_KEY, pj.TOPIC)
topic = (st.text_input("topic", key=TOPIC_KEY, max_chars=200) or "").strip() or pj.TOPIC
ui.hint_ladder(
    f"{LAB}_topic",
    label="Not sure what to try? Hints",
    hints=[
        "First run everything once with the default topic. Change the topic only after you have seen all three results.",
        "Pick a topic where fresh facts matter, such as a tool, a library or a practice that changes quickly. "
        "That is where the research stage has the most to add over the single call.",
        "Keep it one line, in the shape *subject: angle*. For example a topic about evaluating RAG pipelines.",
    ],
    solution=f'topic = "{pj.ALT_TOPIC}"',
    on_use=lambda: lab.__setitem__("apply_topic", True),
)

# ---------------------------------------------------------------- ③ baseline
ui.step(3, "Run the single-LLM baseline", "Run",
        "One call to the small model. It is told to do everything in one shot without separate planning, "
        "judging, or external research.")
if st.button("Run the single LLM", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_single"):
    with ui.run_guard("The baseline"):
        with st.spinner("One model call…"):
            runs["single"] = pj.run_baseline(llm.chat_model(llm.MODEL_SMALL, max_tokens=1500), topic)
        ui.progress_done(LAB, "single")
if "single" in runs:
    show_run(runs["single"])
    st.markdown("Read it before you go on. It is fluent and complete. Ask yourself: which claims in it could you "
                "check, and which decision in it could you trace back to a reason?")

# ---------------------------------------------------------------- ④ focused planner
ui.step(4, "Run the focused planner", "Run",
        "The same task as a four-stage graph. The researcher proposes 1 to 2 focused queries tied to the chosen "
        "option, searches, and hands a compact evidence summary to the writer. Predict first: how many model "
        "calls, and how much longer than the baseline?")
if st.button("Run the focused planner", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_focused"):
    with ui.run_guard("The focused planner"):
        runs["focused"] = run_planner_live("focused", topic)
        ui.progress_done(LAB, "focused")
if "focused" in runs:
    show_run(runs["focused"])
st.caption(f"At most {pj.MAX_SEARCHES['focused']} web searches and 5 model calls per run. Expect about 30 to 45 seconds.")

# ---------------------------------------------------------------- ⑤ broad planner
ui.step(5, "Run the broad planner", "Run",
        "Same graph, same generator, judge and writer. Only the `research` node is swapped: it sees all three "
        "options, asks for 3 to 5 queries and its synthesis prompt is just *Return JSON only*. "
        "This is more test-time compute. Is it a better result?")
if st.button("Run the broad planner", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_broad"):
    with ui.run_guard("The broad planner"):
        runs["broad"] = run_planner_live("broad", topic)
        ui.progress_done(LAB, "broad")
if "broad" in runs:
    show_run(runs["broad"])
st.caption(f"At most {pj.MAX_SEARCHES['broad']} web searches and 5 model calls per run. Expect about 40 to 70 seconds.")

# ---------------------------------------------------------------- ⑥ compare
ui.step(6, "Compare the three runs", "Check",
        "The table fills in as you run the variants. Each planner run proposes its own three options, "
        "so the two planners may follow different angles.")
rows = []
for key, name in VARIANTS.items():
    r = runs.get(key)
    rows.append({
        "Variant": name,
        "Seconds": round(r["elapsed"], 1) if r else None,
        "Model calls": r["llm_calls"] if r else None,
        "Web searches": len(r["searches"]) if r else None,
        "Hand-offs": r["handoffs"] if r else None,
        "Evidence handed to writer (chars)": len((r["final_state"] or {}).get("sources_json") or "") if r else None,
        "Draft (chars)": len(r["draft"]) if r else None,
        "Topic": (r["topic"] if r else "not run yet"),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
done = [k for k in VARIANTS if k in runs]
if len({runs[k]["topic"] for k in done}) > 1:
    st.warning("These runs used different topics. Run the variants again with the current topic for a fair comparison.")
if len(done) >= 2:
    st.bar_chart(pd.DataFrame({"Variant": [VARIANTS[k] for k in done],
                               "Seconds": [round(runs[k]["elapsed"], 1) for k in done]}),
                 x="Variant", y="Seconds", horizontal=True, height=180)
if done:
    st.markdown("**Final drafts**")
    for tab, key in zip(st.tabs([VARIANTS[k] for k in done]), done):
        with tab:
            show_draft(runs[key])
    st.markdown(
        "- **Single LLM:** one call, no explicit hand-offs.\n"
        "- **Planner focused:** clear hand-offs and constrained evidence gathering (1 to 2 searches).\n"
        "- **Planner broad:** clear hand-offs but wider evidence gathering (3 to 5 searches in the notebook, "
        f"{pj.MAX_SEARCHES['broad']} here).\n\n"
        "Use focused planning when you want tighter scope and lower latency."
    )
else:
    st.info("Run at least one variant above.")

# ---------------------------------------------------------------- ⑦ hand-offs
ui.step(7, "Inspect the hand-offs", "Read",
        "Below you can inspect what was handed from one stage to the next. The single LLM has no explicit "
        "hand-offs, so there is nothing to inspect: its reasoning stayed inside one call.")
planner_done = [k for k in ("focused", "broad") if k in runs]
if not planner_done:
    st.info("Run a planner in step ④ or ⑤ first.")
else:
    for col, key in zip(st.columns(len(planner_done), gap="large"), planner_done):
        with col:
            st.markdown(f"**{VARIANTS[key]}**")
            show_handoffs(runs[key])
    st.markdown(
        "Compare hand-off **[3] research → draft** between the two planners: the focused one is constrained to "
        "the chosen option and a few citations, the broad one passes on whatever the searches returned. "
        "Everything the writer knows comes through that hand-off."
    )

# ---------------------------------------------------------------- ⑧ check yourself
ui.check_yourself([
    ("The planner spends five model calls where the baseline spends one. What do you get for the other four?",
     "Three things the single call can't give you: **alternatives** (three options instead of the first idea), "
     "a **checked decision** (a second, stronger model picks one and says why), and **evidence** (searches whose "
     "sources you can open). Whether the final text reads better is a separate question. Often the baseline reads "
     "just as smoothly. What changes is how much of it you can trace and verify."),
    ("Why is the judge a stronger model than the generator?",
     "Generating options is cheap to get roughly right and benefits from variety, so a small model is enough. "
     "Selecting is where an error propagates: research and draft both build on the choice. You spend the stronger "
     "model where a mistake is most expensive, and on a short structured output, so it costs little."),
    ("The judge returns `choice_index`, not a paragraph. Why does that matter?",
     "Structured outputs reduce ambiguity and make routing trivial. The next node reads "
     "`options[choice_index]` with no parsing and no guessing. The code still clamps the index defensively, "
     "because a schema limits the shape of an answer, not its correctness."),
    ("The broad planner ran more searches. Did its draft get better in proportion?",
     "Usually not. It searched more and took longer, but the writer's task and length are the same, its synthesis "
     "prompt says nothing about what the evidence is for, and unfocused evidence can pull the draft away from "
     "the chosen angle. Check the evidence column in the table: more searches do not even guarantee that more "
     "reaches the writer. More test-time compute helps "
     "only where it is aimed: the focused researcher is told what the evidence is for."),
    ("When would you choose the single call anyway?",
     "When the task is low stakes, latency matters, and nobody needs to audit how the result came about. "
     "A planner with a judge earns its cost when a wrong early decision is expensive, when claims need sources, "
     "or when a person has to review the reasoning."),
    ("Where would you add one more stage to this graph?",
     "The notebook suggests a factuality checker or citation verifier between research and drafting. That is the "
     "hand-off where unverified material enters the final text, so validation there lowers propagation error."),
])
ui.takeaway(
    "<b>Intelligence is structured search.</b> Branch into options, judge them, gather evidence, then write. "
    "Test-time compute trades latency for reliability, and it pays off where it is aimed: a strong judge on the "
    "decision, focused research on the choice."
)
