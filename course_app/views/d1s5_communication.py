import pandas as pd
import plotly.express as px
import streamlit as st

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import communication as cm

LAB = "d1s5_communication"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

PROTOCOL_NAME = {"shared_memory": "A · shared memory", "event_driven": "B · event-driven"}

ui.page_header(
    day=1, session=5,
    title="Exchange a communication pattern",
    subtitle=(
        "Keep the same team of three specialist agents, **researcher**, **planner** and **writer**, but swap how "
        "they talk to each other: once through a **shared blackboard**, once through **events**. "
        "The agents and the task stay the same. Watch what changes in what each agent gets to see."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_1_HANDS_ON_SESSION_5_communication_patterns_exchange.ipynb",
)
sm.where_this_fits(
    "d1s5",
    responsible="how information travels between agents: what is written where, who is told, and how much "
                "context each agent receives.",
    builds_on="the multi-agent structure from session 4. The topology says who works with whom. "
              "The protocol, added here, says how information flows between them.",
    breaks_without="passes everything to everyone, or loses hand-offs without anyone noticing.",
)
ui.task_card(
    task="Exchange a communication pattern in a predefined MAS and observe how it affects agent coordination "
         "and communication",
    todos=[
        "**① Read the setup:** one fixed topology, two swappable protocols.",
        "**② Pick `TASK_TYPE`:** the task all three agents work on.",
        "**③ Run Protocol A:** shared memory, a blackboard every agent reads and writes.",
        "**④ Run Protocol B:** event-driven, agents publish compact events to subscribers.",
        "**⑤ Compare:** context per agent, board entries vs event log, the two final outputs.",
        "**⑥ Force failure modes:** a stale write on the board, a dropped event.",
        "**⑦ Change the subscriptions:** reproduce the silent failure yourself, then fix it.",
        "**⑧ Check yourself.**",
    ],
    why=(
        "- **Collaboration pattern** = who works with whom.\n"
        "- **Communication protocol** = how information flows.\n"
        "- Swapping only the protocol changes **context pressure**, **consistency risk** and **traceability**.\n\n"
        "A blackboard is easy to audit but can grow quickly and create stale-write risk. Events reduce "
        "shared-state exposure but can fail silently if routing or subscriptions are wrong."
    ),
    remember="Topology defines structure, protocol defines signal flow. The same three agents behave like a "
             "different system when you change how information reaches them.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def default_subscriptions() -> dict:
    return cm.check_subscriptions(code_input.parse_literal(cm.DEFAULT_SUBSCRIPTIONS, dict, "SUBSCRIPTIONS").value)[0]


def current_brief(task_type: str) -> cm.WorkBrief:
    """One brief per task type, so both protocols work on exactly the same task."""
    if lab.get("brief") is None or lab["brief"].task_type != task_type:
        lab["brief"] = cm.make_brief(task_type)
    return lab["brief"]


def run_live(label: str, fn, *args) -> dict:
    """Run one protocol with live agent-by-agent progress."""
    with st.status(label, expanded=True) as status:
        def on_step(agent, chars):
            status.write(f"`{agent}` done. It received {chars:,} chars of context.")
        result = fn(*args, on_step=on_step)
        ran = len(result["context_log"])
        status.update(label=f"{ran} of 3 agents ran, {result['elapsed']:.1f} s", expanded=False,
                      state="complete" if result["final"] is not None else "error")
    return result


def show_final(result: dict) -> None:
    final = result["final"]
    if final is None:
        st.markdown("*(no final output)*")
        return
    with st.container(border=True):
        st.markdown(final.final_text)
        if final.checklist:
            st.markdown("**Checklist**\n" + "\n".join(f"- {c}" for c in final.checklist))


def show_context(result: dict) -> None:
    ui.metric_row([(f"{item['agent']} received", f"{item['chars']:,} chars") for item in result["context_log"]]
                  + [("Total context", f"{result['total_context_chars']:,} chars")])


def show_board(result: dict) -> None:
    board = result["board"]
    st.caption(f"One board, revision {board.revision}, {len(board.entries)} entries. Every agent reads all of it.")
    for e in board.entries:
        with st.expander(f"`{e.kind}` by {e.author}  ·  {e.entry_id}"):
            st.caption(e.ts)
            st.json(e.content, expanded=2)


def show_events(result: dict) -> None:
    st.caption(f"{len(result['event_log'])} events, linked by one correlation id. "
               "Each agent gets only the events it subscribes to.")
    for ev, d in zip(result["event_log"], result["deliveries"]):
        to = ", ".join(d["delivered_to"]) or "nobody"
        with st.expander(f"`{ev.event_type}` from {ev.producer} → {to}  ·  {ev.event_id}"):
            st.caption(f"{ev.ts} · correlation_id `{ev.correlation_id}`")
            st.json(ev.payload, expanded=2)


def deliveries_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame([{"event_type": d["event_type"], "published by": d["producer"],
                          "delivered to": ", ".join(d["delivered_to"]) or "nobody"} for d in result["deliveries"]])


def stale(result: dict) -> bool:
    return result["task_type"] != task_type


# ---------------------------------------------------------------- ① read
ui.step(1, "One topology, two protocols", "Read")
st.markdown(
    "We keep the same three-agent collaboration pattern in both protocol runs:\n"
    "1. `researcher` gathers key facts and uncertainty\n"
    "2. `planner` turns facts into an actionable plan\n"
    "3. `writer` produces final output for a stakeholder\n\n"
    "Only the communication layer changes."
)
_DOT_HEAD = ('digraph G { rankdir=LR; bgcolor="transparent"; pad=0.1; nodesep=0.3; ranksep=0.45; '
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#8a94a6", '
             'fillcolor="#f3f5f9", fontcolor="#1f2937"]; '
             'edge [color="#8a94a6", fontname="Helvetica", fontsize=9, fontcolor="#6b7280"]; ')
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Protocol A: shared memory (blackboard)**")
    st.graphviz_chart(
        _DOT_HEAD + 'board [label="board\\n(all entries)", shape=cylinder, fillcolor="#dbeafe", color="#2f7de1"]; '
        'researcher -> board [dir=both]; planner -> board [dir=both]; writer -> board [dir=both]; }',
        width="stretch")
    st.markdown("All agents read and write one central board. This is easy to audit but can grow quickly and "
                "create stale-write risk.")
with right:
    st.markdown("**Protocol B: event-driven (publish-subscribe)**")
    st.graphviz_chart(
        _DOT_HEAD + 'researcher -> planner [label="research_ready"]; researcher -> writer [label="research_ready"]; '
        'planner -> writer [label="plan_ready"]; out [label="draft_ready", shape=plaintext, fillcolor="transparent"]; '
        'writer -> out; }',
        width="stretch")
    st.markdown("Agents publish compact events. Subscribers react only to events they care about. This reduces "
                "shared-state exposure but can fail silently if routing/subscriptions are wrong.")
ui.code_panel("The brief and the three agents' output schemas",
              [cm.WorkBrief, cm.ResearchOutput, cm.PlanOutput, cm.WriterOutput, cm.make_brief],
              "Each agent is the same model with a different structured output. The brief is the task they share.")
ui.code_panel("Protocol A: shared memory", [cm.BlackboardEntry, cm.BlackboardState, cm.run_shared_memory],
              "Look at what goes into each `*_context`: the brief plus the whole board so far.")
ui.code_panel("Protocol B: event-driven", [cm.EventEnvelope, cm.subscribers_of, cm.run_event_driven],
              "Look at each `*_context` again: the brief plus only the events delivered to that agent.")
ui.note(f"Differences from the notebook: the model is `{llm.MODEL_DEFAULT}` through OpenRouter instead of an OpenAI "
        "model, with no temperature set. The notebook hard-codes which event each agent consumes. Here the same "
        "routing is written as a small subscription table, so you can see and edit it in step ⑦. With the default "
        "table every agent receives the same context as in the notebook.")

# ---------------------------------------------------------------- ② task type
ui.step(2, "Pick the task", "Change",
        "Both protocols run on the same brief. Start with the notebook's default, `strategic_planning`. "
        "Come back later and try another one.")
TASK_KEY = f"{LAB}_task_type"
if lab.pop("apply_task", False):           # set by "Use this" in the hint ladder
    ss[TASK_KEY] = cm.TASK_TYPE
ss.setdefault(TASK_KEY, cm.TASK_TYPE)
task_type = st.selectbox("TASK_TYPE", list(cm.TASK_LIBRARY), key=TASK_KEY)
brief = current_brief(task_type)
st.json(brief.model_dump(), expanded=2)
ui.hint_ladder(
    f"{LAB}_task",
    label="Not sure which task to pick? Hints",
    hints=[
        "Any of the three works. Run both protocols on one task first, then switch and run both again.",
        "The tasks differ in how much the writer depends on earlier work. `creative_writing` needs little of it, "
        "`strategic_planning` and `research_synthesis` need a lot.",
        "Start with `strategic_planning`: the plan has steps, risks and dependencies, so it is easy to see whether "
        "the writer used what the researcher and the planner produced.",
    ],
    solution='TASK_TYPE = "strategic_planning"  # change to creative_writing or research_synthesis',
    on_use=lambda: lab.__setitem__("apply_task", True),
)

# ---------------------------------------------------------------- ③ protocol A
ui.step(3, "Run Protocol A: shared memory", "Run",
        "Researcher, planner and writer run in turn. Each one receives the brief and the **whole board**, "
        "then appends its own entry. Predict: which agent receives the most context?")
if st.button("Run shared memory", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_shared"):
    with ui.run_guard("Protocol A"):
        lab["shared"] = run_live("Running the blackboard protocol…", cm.run_shared_memory, brief, llm.chat_model(max_tokens=2000))
        ui.progress_done(LAB, "shared")
if "shared" in lab:
    if stale(lab["shared"]):
        st.caption(f":material/warning: This result is for `{lab['shared']['task_type']}`. Run again for the task you picked.")
    show_context(lab["shared"])
    show_final(lab["shared"])
st.caption("3 model calls per run, about 20 to 40 seconds.")

# ---------------------------------------------------------------- ④ protocol B
ui.step(4, "Run Protocol B: event-driven", "Run",
        "Same agents, same brief. Now each agent publishes an event when it is done, and an agent only receives "
        "the events it subscribes to. Predict: which numbers will change, and which agent is affected most?")
if st.button("Run event-driven", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_event"):
    with ui.run_guard("Protocol B"):
        lab["event"] = run_live("Running the event-driven protocol…", cm.run_event_driven, brief,
                                llm.chat_model(max_tokens=2000), default_subscriptions())
        ui.progress_done(LAB, "event")
if "event" in lab:
    if stale(lab["event"]):
        st.caption(f":material/warning: This result is for `{lab['event']['task_type']}`. Run again for the task you picked.")
    show_context(lab["event"])
    show_final(lab["event"])
st.caption("3 model calls per run, about 20 to 40 seconds.")

# ---------------------------------------------------------------- ⑤ compare
ui.step(5, "Compare coordination", "Check",
        "Same team, same task, different protocol. Context size is counted the way the notebook does it: "
        "the characters of the context each agent was given.")
both = [lab[k] for k in ("shared", "event") if k in lab]
if not both:
    st.info("Run the protocols in steps ③ and ④ first.")
else:
    if len({r["task_type"] for r in both}) > 1:
        st.warning("The two runs used different tasks. Run both on the same task for a fair comparison.")
    chart_rows = [{"agent": item["agent"], "chars": item["chars"], "protocol": PROTOCOL_NAME[r["protocol"]]}
                  for r in both for item in r["context_log"]]
    fig = px.bar(pd.DataFrame(chart_rows), x="agent", y="chars", color="protocol", barmode="group", text="chars",
                 category_orders={"agent": list(cm.AGENTS)},
                 color_discrete_map={PROTOCOL_NAME["shared_memory"]: "#2f7de1", PROTOCOL_NAME["event_driven"]: "#1fa37a"},
                 labels={"chars": "context chars received", "agent": ""}, height=300)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch", key=f"{LAB}_context_chart")
    st.dataframe(pd.DataFrame([{
        "Protocol": PROTOCOL_NAME[r["protocol"]],
        "Total context chars": r["total_context_chars"],
        "Seconds": round(r["elapsed"], 1),
        "Consistency risk": r["consistency_risk"],
        "Traceability": r["traceability"],
    } for r in both]), hide_index=True, width="stretch")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**The board** (Protocol A)")
        if "shared" in lab:
            show_board(lab["shared"])
        else:
            st.caption("Not run yet.")
    with right:
        st.markdown("**The event log** (Protocol B)")
        if "event" in lab:
            show_events(lab["event"])
        else:
            st.caption("Not run yet.")
    st.markdown("**Final outputs**")
    left, right = st.columns(2, gap="large")
    with left:
        st.caption("Shared memory")
        if "shared" in lab:
            show_final(lab["shared"])
    with right:
        st.caption("Event-driven")
        if "event" in lab:
            show_final(lab["event"])
    st.markdown(
        "On the blackboard every agent receives the brief twice (once directly, once inside the board) plus every "
        "entry so far, whether it needs it or not. With events an agent receives the brief and the payloads "
        "addressed to it. With three agents the gap is small. It grows with every agent and every round you add."
    )

# ---------------------------------------------------------------- ⑥ failure modes
ui.step(6, "Force failure modes", "Run",
        "This step intentionally introduces anti-patterns so you can see where production systems collapse. "
        "It reuses the results from steps ③ and ④ and makes no model calls.")
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Shared memory: bloat and a stale write**")
    if "shared" not in lab:
        st.info("Run Protocol A in step ③ first.")
    elif st.button("Inject the blackboard failure", icon=":material/bug_report:", key=f"{LAB}_fail_shared"):
        lab["sm_fail"] = {**cm.inject_shared_memory_failure(lab["shared"]), **cm.simulate_stale_write(lab["shared"]),
                          "before": lab["shared"]["context_log"][-1]["chars"]}
        ui.progress_done(LAB, "fail_shared")
    if "sm_fail" in lab and "shared" in lab:
        f = lab["sm_fail"]
        ui.metric_row([("Writer context before", f"{f['before']:,} chars"),
                       ("With history and debug noise", f"{f['bloated_payload_chars']:,} chars")])
        st.markdown("Nobody prunes a shared board, so old updates and debug notes ride along into every prompt.")
        st.markdown(f"`{f['stale_write_note']}`")
        st.dataframe(pd.DataFrame(f["rows"]), hide_index=True, width="stretch")
        st.error(f"`writer_b` read the board at revision {f['n']}. The planner then changed the plan. `writer_b` "
                 "wrote its draft anyway and the board accepted it. The newest entry on the board is now based "
                 "on outdated state, and nothing flags it.")
        st.caption(f"With a revision check on write (compare-and-set) the same write would be {f['with_revision_check']}.")
with right:
    st.markdown("**Event-driven: a dropped event and fan-out**")
    if "event" not in lab:
        st.info("Run Protocol B in step ④ first.")
    elif st.button("Inject the event failure", icon=":material/bug_report:", key=f"{LAB}_fail_event"):
        lab["ev_fail"] = cm.inject_event_failure(lab["event"])
        ui.progress_done(LAB, "fail_event")
    if "ev_fail" in lab:
        f = lab["ev_fail"]
        ui.metric_row([("Event type published", f["dropped_event_type"]),
                       ("Delivered to", ", ".join(f["delivered_to"]) or "nobody")])
        st.error("The researcher's event went out as `research_rdy` instead of `research_ready`. "
                 "The typo means a missed subscription: no agent listens to that name, so the planner never starts. "
                 "No exception, no log line, no output.")
        ui.metric_row([("Shadow subscribers on one event", f["fanout_subscribers"]),
                       ("Duplicate work risk", f["duplicate_work_risk"])])
        st.markdown("The opposite mistake: eight subscribers nobody remembers all react to the same event, "
                    "and each one triggers its own work.")
ui.code_panel("The failure injections", [cm.inject_shared_memory_failure, cm.simulate_stale_write, cm.inject_event_failure])

# ---------------------------------------------------------------- ⑦ change the subscriptions
ui.step(7, "Change the subscriptions: break it, then fix it", "Change",
        "This table is the whole routing of Protocol B: which agent listens to which event type. "
        "**Reproduce the dropped event yourself:** change the planner's `\"research_ready\"` to `\"research_rdy\"` "
        "and run. Then fix it and run again. You can also try other changes, for example a writer that listens "
        "only to `\"plan_ready\"`.")
SUBS_KEY = f"{LAB}_subs"
left, right = st.columns([1.1, 1], gap="large")
with left:
    subs_text = code_input.editor(cm.DEFAULT_SUBSCRIPTIONS, SUBS_KEY, lines=(6, 12))
parsed = code_input.parse_literal(subs_text, dict, "SUBSCRIPTIONS")
if parsed.ok:
    subs, shape_error = cm.check_subscriptions(parsed.value)
    if shape_error:
        parsed = code_input.Parsed(error=shape_error)
with right:
    st.markdown("**Events the agents publish**")
    st.markdown("\n".join(f"- `{t}` (from `{a}`)" for t, a in zip(cm.EVENT_TYPES, cm.AGENTS)))
    st.caption("The researcher starts from the brief. The planner runs once `research_ready` reaches it. "
               "The writer runs once every event type in its list has reached it.")
ui.editor_feedback(parsed)
col1, col2, col3 = st.columns([1.2, 1, 1])
with col1:
    if st.button("Run event-driven with this table", type="primary", icon=":material/play_arrow:",
                 disabled=not parsed.ok, key=f"{LAB}_run_subs"):
        with ui.run_guard("The run"):
            lab["subs_run"] = run_live("Running with your subscriptions…", cm.run_event_driven, brief,
                                       llm.chat_model(max_tokens=2000), subs)
            ui.progress_done(LAB, "subscriptions")
with col2:
    if st.button("Put the typo in for me", key=f"{LAB}_break_subs", icon=":material/bug_report:"):
        code_input.set_editor(SUBS_KEY, cm.BROKEN_SUBSCRIPTIONS.strip())
        st.rerun()
with col3:
    ui.reset_button(SUBS_KEY, cm.DEFAULT_SUBSCRIPTIONS)
st.caption("Up to 3 model calls per run. A run where agents never start costs fewer.")
if "subs_run" in lab:
    result = lab["subs_run"]
    ran = [item["agent"] for item in result["context_log"]]
    st.markdown("**Who received what**")
    st.dataframe(deliveries_table(result), hide_index=True, width="stretch")
    st.markdown("**Agents that ran:** " + ", ".join(f"`{a}`" for a in ran)
                + "  ·  **never ran:** " + (", ".join(f"`{a}`" for a in cm.AGENTS if a not in ran) or "none"))
    if result["final"] is None:
        st.error("The run finished without an error and without a final output. That is what a silent failure "
                 "looks like: nothing crashed, so nothing tells you where to look.")
        with st.expander("Why did nothing happen?"):
            st.markdown("\n".join(f"- {n}" for n in cm.diagnose(result)) or "No obvious cause found.")
            st.markdown("You only see this because the lab records every delivery. The bus itself matched strings "
                        "and moved on.")
    else:
        st.success("The chain completed: every agent received its events and the writer produced the final output.")
        show_context(result)
        notes = cm.diagnose(result)
        if notes:
            st.markdown("Worth a look anyway:\n" + "\n".join(f"- {n}" for n in notes))
        show_final(result)
ui.hint_ladder(
    f"{LAB}_subs",
    hints=[
        "Events are routed by an exact string match on the event type. The table has to use the names the "
        "agents actually publish, listed next to the editor.",
        "The shape is a dict: agent name → list of event type strings. The planner needs the researcher's event. "
        "The writer needs the researcher's event and the planner's event.",
        "`\"planner\": [\"research_ready\"]` and `\"writer\": [\"research_ready\", \"plan_ready\"]`. "
        "Check every letter of `research_ready`.",
    ],
    solution=cm.DEFAULT_SUBSCRIPTIONS,
    editor_key=SUBS_KEY,
    label="Chain broken and not sure why? Hints",
)

# ---------------------------------------------------------------- ⑧ check yourself
ui.check_yourself([
    ("Which protocol looked better for your selected task and why?",
     "There is no single right answer, but there is a way to argue it. Look at what the writer needed. "
     "If the final output depends on everything earlier agents produced and you want one place to audit, the "
     "blackboard is the simpler fit. If each agent needs only a small, well-defined input, events keep contexts "
     "small and agents decoupled. For a three-step task like this both produce a comparable result. "
     "The difference shows in the numbers of step ⑤ and in the failures of step ⑥, not in the prose."),
    ("What did you trade off: latency, consistency, or observability?",
     "**Shared memory** buys observability (one board shows the whole story) and pays with context size, which "
     "is latency and cost, and with consistency risk from stale writes. **Event-driven** buys small contexts and "
     "loose coupling and pays with observability: you need event ids, correlation ids and a delivery log to "
     "reconstruct what happened, and routing mistakes are silent."),
    ("The writer on the blackboard received more context than the writer on events. Where did the extra characters come from?",
     "From the board itself: it contains the brief again, the entry metadata, and every earlier entry in full. "
     "Nothing on a blackboard decides what an agent needs. Everyone gets everything. That is context pressure, "
     "and it grows with each entry."),
    ("In step ⑦ the mistyped subscription raised no error. What would have caught it?",
     "A contract on event names. The publisher side has one here: `EventEnvelope.event_type` is a `Literal`, "
     "so the researcher cannot publish `research_rdy`. The subscription table was just strings. Validating "
     "subscriptions against the known event types at start-up, alerting on events with zero subscribers, and a "
     "timeout on agents that wait too long would each have turned the silent failure into a visible one."),
    ("What would have stopped `writer_b`'s stale write?",
     "A revision check on write: `writer_b` says which revision it read, and the board rejects the write if it "
     "has moved on (optimistic locking, compare-and-set). The board already counts revisions. It just doesn't "
     "use them to guard writes."),
    ("Production systems rarely pick one protocol. What would a hybrid look like here?",
     "Events for signalling (*research is ready*) with a small payload or a reference, and a shared store for "
     "the content itself, read selectively. Agents are triggered by events but fetch only what they need. "
     "That keeps contexts small and still leaves one place to audit."),
])
ui.takeaway(
    "<b>Topology defines structure, protocol defines signal flow.</b> A blackboard gives every agent everything "
    "and one place to audit, at the price of context size and stale writes. Events give each agent only what it "
    "subscribes to, at the price of silent routing failures. Most production systems combine the two."
)
