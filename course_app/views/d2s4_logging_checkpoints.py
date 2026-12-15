import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import logging_checkpoints as lc

LAB = "d2s4_logging_checkpoints"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session
FORMAT_KEY = f"{LAB}_format"

ui.page_header(
    day=2, session=4,
    title="Log transitions, inspect checkpoints",
    subtitle=(
        "You can't judge an agent's stability from its final answer alone. Here **one small logging function** "
        "records each **state transition** of a LangGraph workflow. You run the workflow twice with a **tiny change** "
        "in the user message, then compare the logged steps and the checkpoint history: same graph path or not, "
        "same tool usage or not."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_SESSION_4_langgraph_logging_checkpointing.ipynb",
)
sm.where_this_fits(
    "d2s4",
    responsible="making every run visible: which node ran, what it wrote to state, and a replayable history per "
                "conversation thread.",
    builds_on="the state machine from Day 1: because control flow is explicit, every transition can be logged "
              "and checkpointed.",
    breaks_without="gives you a final answer and nothing else. When two runs differ you can't say where they "
                   "diverged, and a support ticket can't be matched to what the agent did.",
)
ui.task_card(
    task="Add tracking to your workflow with one simple logging function that prints each state transition; run "
         "the workflow twice with small changes in the input and compare the differences in the logged steps to "
         "evaluate stability",
    todos=[
        "**① Read the graph and the one logging helper.**",
        "**② Run A:** the notebook's message. Read the log lines, one per transition.",
        "**③ Run B:** the same task with a tiny wording change, or your own small change.",
        "**④ Compare transitions:** node sequences, tool calls and arguments, final answers.",
        "**⑤ Change the log line:** edit the format of the one logging function.",
        "**⑥ Inspect the checkpoint history** of each thread, oldest to newest.",
        "**⑦ Read how to persist checkpoints with SQLite, then check yourself.**",
    ],
    why=(
        "Agents are stochastic distributed systems. The same graph can take a different path on a slightly "
        "different input.\n"
        "- **Logging state transitions exposes hidden drift:** `stream_mode=\"updates\"` yields one dict per graph "
        "step, `{node_name: partial_state_update}`. That is a practical definition of a visible transition.\n"
        "- **Stability is measurable:** equal node sequences are a structural notion of stability.\n"
        "- **Small input perturbations reveal fragility:** change one word and see what moves.\n"
        "- **Checkpoints** let you reconstruct, after the fact, what a thread contained at every step."
    ),
    remember="Use logging for live debugging, and checkpoint history for post-hoc reconstruction of messages and "
             "graph position per conversation thread.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def runtime() -> dict:
    """This session's checkpointer and compiled graph. Built on first use."""
    if "app" not in lab:
        lab["checkpointer"] = InMemorySaver()
        lab["app"] = lc.build_app(llm.chat_model(temperature=0, max_tokens=lc.MAX_TOKENS), lab["checkpointer"])
        lab["runs"] = 0
    return lab


def current_format() -> str:
    """The log format in the editor of step ⑤ if it is valid, otherwise the notebook's."""
    parsed = lc.parse_log_format(ss.get(f"{FORMAT_KEY}__text", lc.LOG_FORMAT_SOURCE))
    return parsed.value if parsed.ok else lc.LOG_FORMAT


def run_live(which: str, text: str) -> dict:
    """One tracked run on a fresh thread, with live progress."""
    rt = runtime()
    rt["runs"] += 1
    run_label, thread_id = f"run_{which}", f"stability-demo-{which}-{rt['runs']}"
    with st.status(f"Running {run_label} on thread `{thread_id}`…", expanded=True) as status:
        def on_step(step, nodes):
            status.write(f"step {step}: `{', '.join(nodes)}`")
        result = lc.run_tracked(rt["app"], run_label, thread_id, text, log_format=current_format(), on_step=on_step)
        if result["error"]:
            status.update(label=f"Stopped by the recursion limit after {len(result['node_sequence'])} steps", state="error")
        else:
            status.update(label=f"Done in {len(result['node_sequence'])} steps", state="complete", expanded=False)
    return result


def path_of(result: dict) -> str:
    return " → ".join(["START", *[f"`{n}`" for n in result["node_sequence"]], "…" if result["error"] else "END"])


def show_run(result: dict) -> None:
    st.caption(f"run label `{result['run_label']}` · thread_id `{result['thread_id']}`")
    st.markdown(f"**Path through the graph:** {path_of(result)}")
    if result["error"]:
        st.error(f"The run was stopped: `{result['error']}`")
    st.markdown("**Log lines, as `log_state_transition` wrote them**")
    st.code("\n".join(result["log_lines"]) or "(no transitions logged)", language="log", wrap_lines=True)
    answer = lc.final_answer_of(result)
    if answer:
        st.markdown("**Final answer**")
        with st.container(border=True):
            st.markdown(answer)


# ---------------------------------------------------------------- ① read
ui.step(1, "The graph and the one logging helper", "Read")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "- **The graph** is a minimal LangGraph loop: `llm` → optional `tools` → `llm` → …\n"
        "- **Two tiny tools**, `word_stats` and `add_small`, are enough to force a **tool path** vs a **direct "
        "answer path**. That is what you usually care about when eyeballing stability.\n"
        "- **`stream_mode=\"updates\"`** yields one dict per graph step: `{node_name: partial_state_update}`.\n"
        "- **`log_state_transition`** is the single function of the exercise: it turns each update into one log "
        "line per node. You can reuse it anywhere you already have stream chunks.\n"
        "- **`InMemorySaver`** checkpoints every step, so each `thread_id` keeps a replayable history."
    )
with right:
    ui.show_graph(code_input.Wiring(
        nodes={"llm": "llm_node", "tools": "tool_node"},
        edges=[(code_input.START, "llm"), ("tools", "llm")],
        conditionals=[("llm", "route_after_llm", {"tools": "tools", code_input.END: code_input.END})],
    ))
    st.caption("Solid arrow: always taken. Dashed arrow: chosen by the router after each model call.")
ui.code_panel("Simple tools", [t.func for t in lc.TOOLS])
ui.code_panel("State, system prompt, router and graph", [lc.AgentState, lc.route_after_llm, lc.build_app],
              f"The system prompt:\n\n> {lc.SYSTEM}")
ui.code_panel("The wiring, as in the notebook", lc.WIRING)
ui.code_panel("One logging helper + tracked run",
              [lc.summarize_update, lc.log_state_transition, lc.run_tracked],
              "`summarize_update` shortens one node's write to state. `log_state_transition` logs one line per node. "
              "`run_tracked` streams the graph, logs every transition and returns the node order plus the final "
              "checkpoint view.", expanded=True)
ui.code_panel("Where the log lines go", [lc.setup_workflow_logging, lc.ListHandler, lc.render_log_line])
ui.note("The notebook logs to one process-wide `logging` logger that prints to stderr. Many attendees share this "
        "server, so here every run gets its own logger and its lines are collected in a list and shown on the page. "
        "The log line is a template (`LOG_FORMAT`) so you can edit it in step ⑤. The notebook calls "
        "`openai/gpt-5.4-nano`; the lab uses the course default model on OpenRouter with `temperature=0`. "
        f"Runs are capped at `recursion_limit={lc.RECURSION_LIMIT}`, as in the notebook.")

# ---------------------------------------------------------------- ② run A
ui.step(2, "Run A: the baseline", "Run",
        "The message deliberately asks the model to **use the tool**, so the run is likely to visit "
        "`llm → tools → llm`. Predict the log lines before you run it.")
prompt_a = st.text_area("Prompt A (user message)", lc.PROMPT_A, height=80, key=f"{LAB}_prompt_a",
                        max_chars=lc.MAX_PROMPT_CHARS)
if st.button("Run A", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_a", disabled=not prompt_a.strip()):
    with ui.run_guard("Run A"):
        lab["a"] = run_live("a", prompt_a)
        ui.progress_done(LAB, "run_a")
if "a" in lab:
    show_run(lab["a"])
    st.markdown(
        "One line per transition. Each line says which **run**, which **step**, which **thread**, which **node** "
        "wrote to state, and a short **summary** of what it wrote."
    )

# ---------------------------------------------------------------- ③ run B
ui.step(3, "Run B: a tiny change in the input", "Run",
        "Same task, tiny wording change: the notebook replaces *exactly* with *precisely*. Small input changes can "
        "flip behavior when temperature is non-zero or when the instruction is ambiguous. Here `temperature=0` "
        "makes paths more repeatable, which is useful for a baseline. You can also type your own small change.")
pending = lab.pop("apply_prompt_b", None)      # set by "Use this" in the hint ladder
if pending:
    ss[f"{LAB}_prompt_b"] = pending
ss.setdefault(f"{LAB}_prompt_b", lc.PROMPT_B)
prompt_b = st.text_area("Prompt B (user message)", height=80, key=f"{LAB}_prompt_b", max_chars=lc.MAX_PROMPT_CHARS)
if prompt_b.strip() == prompt_a.strip():
    st.caption("Prompt B is identical to prompt A. That is a valid experiment too: it tests repeatability.")
ui.hint_ladder(
    f"{LAB}_perturb",
    label="Which small change should I try? Hints",
    hints=[
        "Keep the task and the sentence to count. Change one word or one short phrase, so that any difference in "
        "the logs has one cause.",
        "There are two kinds of small change. One keeps the meaning (*exactly* → *precisely*, a typo, other "
        "punctuation): the path should stay the same. The other touches the part of the message that decides the "
        "route, here the words *using the tool*.",
        "Replace *exactly using the tool* with *yourself, without a tool*. Three words change. Now look at whether "
        "the `tools` node still appears in the log of run B.",
    ],
    solution=lc.PROMPT_B_NO_TOOL,
    solution_lang="text",
    on_use=lambda: lab.__setitem__("apply_prompt_b", lc.PROMPT_B_NO_TOOL),
)
col_run, col_reset = st.columns([1, 1])
with col_run:
    if st.button("Run B", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_b", disabled=not prompt_b.strip()):
        with ui.run_guard("Run B"):
            lab["b"] = run_live("b", prompt_b)
            ui.progress_done(LAB, "run_b")
with col_reset:
    if st.button("Reset prompt B to the notebook's", icon=":material/restart_alt:", key=f"{LAB}_reset_b"):
        lab["apply_prompt_b"] = lc.PROMPT_B
        st.rerun()
if "b" in lab:
    show_run(lab["b"])

# ---------------------------------------------------------------- ④ compare
ui.step(4, "Compare transitions (stability)", "Check",
        "Equality of **`node_sequence`** is a **structural** notion of stability: the same nodes fired in the same "
        "order. The **final natural-language answer** can still differ slightly even when the path matches.")
if "a" in lab and "b" in lab:
    a, b = lab["a"], lab["b"]
    cmp = lc.compare_runs(a, b)
    st.dataframe(pd.DataFrame({
        "": ["Prompt", "Node sequence", "Tool calls", "Tool arguments", "Tool results", "Final answer"],
        "Run A": [a["prompt"], " → ".join(a["node_sequence"]),
                  ", ".join(c["tool"] for c in cmp["calls_a"]) or "(none)",
                  " | ".join(c["args"] for c in cmp["calls_a"]) or "(none)",
                  " | ".join(c["result"] for c in cmp["calls_a"]) or "(none)", cmp["answer_a"]],
        "Run B": [b["prompt"], " → ".join(b["node_sequence"]),
                  ", ".join(c["tool"] for c in cmp["calls_b"]) or "(none)",
                  " | ".join(c["args"] for c in cmp["calls_b"]) or "(none)",
                  " | ".join(c["result"] for c in cmp["calls_b"]) or "(none)", cmp["answer_b"]],
    }), hide_index=True, width="stretch")
    if cmp["same_path"]:
        st.success(f"**Same path? True.** Both runs fired `{' → '.join(a['node_sequence'])}`. "
                   "Structurally, this small change did not move the workflow.")
    else:
        st.warning(f"**Same path? False.** Run A fired `{' → '.join(a['node_sequence']) or '(nothing)'}`, "
                   f"run B fired `{' → '.join(b['node_sequence']) or '(nothing)'}`. "
                   "A small change in the input changed which nodes ran.")
    ui.metric_row([
        ("Same node sequence", "yes" if cmp["same_path"] else "no"),
        ("Same tools called", "yes" if cmp["same_tools"] else "no"),
        ("Same tool arguments", "yes" if cmp["same_args"] else "no"),
        ("Same final text", "yes" if cmp["same_answer"] else "no"),
    ])
    if cmp["same_path"] and not cmp["same_answer"]:
        st.caption("Same path, different wording in the answer. `temperature=0` makes runs more repeatable, "
                   "it does not make them identical. Run A again with the same prompt and compare.")
    ui.code_panel("How the notebook compares", '''
        print("Node sequence A:", r_a["node_sequence"])
        print("Node sequence B:", r_b["node_sequence"])
        print("Same path?", r_a["node_sequence"] == r_b["node_sequence"])
    ''')
    ui.code_panel("What the lab adds to the comparison", [lc.tool_calls_of, lc.compare_runs])
    ui.progress_done(LAB, "compare")
else:
    st.info("Run A and run B first. The comparison appears here.")

# ---------------------------------------------------------------- ⑤ change the log line
ui.step(5, "Change the log line", "Change",
        "The whole tracking is one function, and its output is one line. Decide what that line should contain. "
        "Edit `LOG_FORMAT`: reorder the fields, drop one, add your own text. Available placeholders: "
        + ", ".join(f"`{{{f}}}`" for f in lc.LOG_FIELDS) + ".")
left, right = st.columns([1.15, 1], gap="large")
with left:
    format_text = code_input.editor(lc.LOG_FORMAT_SOURCE, FORMAT_KEY, lines=(2, 5))
    parsed = lc.parse_log_format(format_text)
    ui.editor_feedback(parsed)
    ui.reset_button(FORMAT_KEY, lc.LOG_FORMAT_SOURCE, label="Reset to the notebook's format")
with right:
    st.markdown("**Your format, applied**")
    if parsed.ok:
        done = [lab[k] for k in ("a", "b") if k in lab]
        if done:
            for result in done:
                st.caption(f"`{result['run_label']}`, replayed from its stored updates (no model call)")
                st.code("\n".join(lc.replay_log(result, parsed.value)) or "(no transitions)", language="log",
                        wrap_lines=True)
        else:
            st.caption("A sample line (run A or B to see your real transitions here)")
            st.code(lc.render_log_line(parsed.value, run="run_a", step=0, thread="stability-demo-a-1", node="llm",
                                       summary="llm → tool_calls=['word_stats']"), language="log", wrap_lines=True)
        st.caption("New runs in steps ② and ③ use this format too.")
    else:
        st.caption("Fix the format on the left, or reset it. Until then runs keep the notebook's format.")
ui.hint_ladder(
    f"{LAB}_format",
    hints=[
        "Think about who reads the line. To compare two runs by eye you mostly need the **node** and the "
        "**summary**. To find one conversation in a production log you need the **thread**.",
        "It is one string in quotes. Text outside braces is printed as is; `{node}` and the other placeholders are "
        "filled in for every transition. Only the five plain names work: no `{node.upper()}`, no `{step:03}`.",
        "For a compact line that is easy to diff between runs, leave out the thread (it differs in every run) "
        "and put the node first: `\"{node} @ step {step} ({run}): {summary}\"`.",
    ],
    solution='LOG_FORMAT = "{node} @ step {step} ({run}): {summary}"',
    editor_key=FORMAT_KEY,
)

# ---------------------------------------------------------------- ⑥ checkpoints
ui.step(6, "Checkpoint history per thread_id", "Read",
        "With a checkpointer compiled into the graph, LangGraph records **checkpoints** for each thread. "
        "`get_state_history` walks backward from the latest snapshot; here it is reversed to read oldest → newest. "
        "Use this to correlate **what the user said** with **how many LLM/tool turns** were persisted. That is handy "
        "when a log line and a support ticket do not obviously match.")
if "a" in lab or "b" in lab:
    for col, which in zip(st.columns(2, gap="large"), ("a", "b")):
        with col:
            if which not in lab:
                st.caption(f"Run {which.upper()} has not been run yet.")
                continue
            result = lab[which]
            rows = lc.checkpoint_timeline(lab["app"], result["config"])
            st.markdown(f"**Thread `{result['thread_id']}`: {len(rows)} checkpoint(s)**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        "Read one table top to bottom: `next` is the node that runs after this checkpoint, and `messages` grows by "
        "one with every node. The log told you what each node **wrote**; the checkpoints tell you what the state "
        "**was** at every step, and they are still there after the run."
    )
    ui.progress_done(LAB, "checkpoints")
else:
    st.info("Run A or run B first. Each run's thread gets its own timeline here.")
ui.code_panel("The timeline function (the notebook's print_checkpoint_timeline, as table rows)", lc.checkpoint_timeline)

# ---------------------------------------------------------------- ⑦ persist
ui.step(7, "Persist checkpoints (SQLite)", "Read",
        "`InMemorySaver` forgets everything when the process stops. For demos and small apps, `SqliteSaver` / "
        "`AsyncSqliteSaver` give you **durable** history without Postgres. The pattern is: create a saver, "
        "optionally call `setup()`, pass it to `compile(checkpointer=...)`, and keep using the same **`thread_id`** "
        "APIs. In production you typically use the SQLite or Postgres savers; the compile + `thread_id` + history "
        "APIs stay the same.")
st.code(lc.SQLITE_SNIPPET, language="python")
ui.note("Read only: the lab does not write files on the server. Try this in the notebook; it needs the "
        "`langgraph-checkpoint-sqlite` package.")

# ---------------------------------------------------------------- check yourself
ui.check_yourself([
    ("Run A logged three lines. Why three, and what does each one stand for?",
     "One line per **transition**, that is per node update from `stream_mode=\"updates\"`: `llm` wrote a tool "
     "call, `tools` wrote the tool result, `llm` wrote the final answer. The user message is input, not a node "
     "update, so it is not logged (but it is in the first checkpoints)."),
    ("Both runs show the same node sequence. Does that mean the agent is stable?",
     "It means it is **structurally** stable for this one perturbation: the same nodes fired in the same order. "
     "The tool arguments and the final text can still differ, and another small change may flip the path. "
     "Stability is something you measure over many perturbations, not something you see once."),
    ("Which small change is most likely to flip the path from `llm → tools → llm` to just `llm`?",
     "One that touches the routing decision. The system prompt says to use `word_stats` *when the user asks for "
     "counts on a specific string*; the message adds *using the tool*. Remove or contradict that instruction and "
     "the model may answer directly. Synonyms elsewhere in the sentence rarely matter. Fragility sits where the "
     "instruction is ambiguous."),
    ("`temperature=0`, same prompt, two runs. Will the logs be identical?",
     "The path usually is; the final wording often is not. Temperature 0 makes paths more repeatable, which is "
     "useful for a baseline, but providers do not guarantee identical output. That is why you log and compare "
     "instead of assuming."),
    ("When would you look at the log, and when at the checkpoint history?",
     "The **log** is for live debugging: a stream of what each node wrote, as it happens, across all threads. "
     "**Checkpoint history** is for post-hoc reconstruction: for one `thread_id`, the full messages and the graph "
     "position at every step. A support ticket gives you a thread; the checkpoints give you what happened in it."),
    ("Why did every run in this lab get a fresh `thread_id`?",
     "So the two histories stay separate and comparable. Running B on A's thread would append to A's messages: "
     "the model would see A's question and answer first, and the comparison would no longer test a small change "
     "in the input."),
])
ui.takeaway(
    "<b>Stability is measurable.</b> Log every state transition with one small function, run the workflow again "
    "with a small change, and compare the steps. Use <b>logging</b> for live debugging, and <b>checkpoint "
    "history</b> for post-hoc reconstruction of messages and graph position per conversation thread."
)
