import json

import pandas as pd
import streamlit as st

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import hitl as h

LAB = "d1s3_hitl"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

ui.page_header(
    day=1, session=3,
    title="Human-in-the-loop gate",
    subtitle=(
        "An agent that can change a subscription, run SQL or close an account should not do all of that alone. "
        "Here you put a **human gate** into an agent workflow and then sit in the reviewer's chair: the run pauses "
        "at an **interrupt**, you **approve**, **edit** or **reject**, the run resumes, and you check what your "
        "decision did to the data."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_1_HANDS_ON_SESSION_3_HITL.ipynb",
)
sm.where_this_fits(
    "d1s3",
    responsible="the authority boundary: which tool calls run on their own, which ones pause, and what a reviewer "
                "may do when they pause.",
    builds_on="Session 1's state and checkpointer. A run can only wait for a person if its state is saved under a "
              "`thread_id`.",
    breaks_without="executes every tool call the model produces, including the destructive ones, and leaves no "
                   "record of who agreed to what.",
)
ui.task_card(
    task="Insert a human-in-the-loop gate into your own agent workflow",
    todos=[
        "**① Read:** the two patterns and the reviewer's decision cheat sheet.",
        "**② Pattern A:** a draft, a review interrupt and a feedback loop you drive.",
        "**③ Pattern B:** an agent whose sensitive tools pause. Review three requests, then verify the database.",
        "**④ TODO, edit the policy:** make it stricter and review three more requests under your policy.",
        "**⑤ Ordered decisions:** one interrupt, several actions. Decide each, in order.",
        "**⑥ Inspect the paused state** before you resume.",
        "**⑦ Streaming and the audit log:** every decision you made, with a timestamp.",
        "**⑧ Check yourself.**",
    ],
    why=(
        "Interrupts are where you apply policy, not just mechanics. The point is to practice safe human judgment "
        "before execution.\n"
        "- **The policy is your safety contract:** safe reads run automatically, writes, deletes and financial "
        "operations pause, and the decision options match the risk.\n"
        "- **An interrupt is a saved run, not a crashed one:** the checkpointer keeps the thread until a person "
        "answers.\n"
        "- **The reviewer is accountable:** decisions must be explicit and policy-based, and the audit log should "
        "reflect real human judgment, including the reason for a rejection.\n"
        "- **Do not stop at the decision screen:** always verify the downstream state afterwards."
    ),
    remember="A human-in-the-loop gate is a policy, written in code: which actions pause, what the reviewer may "
             "decide, and a log of every decision. An interrupt is not a failure. It is governance.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- session objects
def session() -> dict:
    """The mock world, the checkpointer and the compiled graphs: built once per browser session."""
    if "ops" not in lab:
        lab["ops"] = h.CustomerOps()
        lab["cp"] = h.new_checkpointer()      # one InMemorySaver: paused runs must survive Streamlit reruns
        lab["model"] = llm.chat_model(max_tokens=1500)
        lab["agent"] = h.build_agent(lab["model"], lab["ops"], h.BASELINE_POLICY, lab["cp"])
        lab["draft_app"] = h.build_feedback_graph(llm.chat_model(max_tokens=1200), lab["cp"])
        lab["runs"] = {}
    return lab


S = session()
ops: h.CustomerOps = S["ops"]
runs: dict = S["runs"]


def as_json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def policy_table(policies: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for tool_name in h.TOOL_NAMES:
        row = {"tool": tool_name}
        for label, policy in policies.items():
            allowed = h.allowed_decisions(policy, tool_name)
            row[label] = " / ".join(allowed) if allowed else "runs without review"
        rows.append(row)
    return pd.DataFrame(rows)


def show_world(snapshot: dict, title: str) -> None:
    st.markdown(f"**{title}**")
    st.dataframe(pd.DataFrame(h.db_rows(snapshot)), hide_index=True, width="stretch")
    feedback = snapshot["feedback_log"]
    st.caption(f"Feedback log: {len(feedback)} entr{'y' if len(feedback) == 1 else 'ies'} · "
               f"SQL statements executed (mock): {len(snapshot['sql_log'])}")
    for item in feedback:
        st.caption(f":material/sticky_note_2: `{item['customer_id']}`: {item['feedback']}")
    for query in snapshot["sql_log"]:
        st.caption(f":material/database: `{query}`")


def show_changes(before: dict, after: dict) -> None:
    changes = h.diff_snapshots(before, after)
    if changes:
        st.markdown("**What this did to the mock database**\n\n" + "\n".join(f"- {c}" for c in changes))
    else:
        st.markdown("**What this did to the mock database:** nothing changed.")


def reset_world_button(key: str) -> None:
    if st.button("Reset the mock database", key=f"{LAB}_{key}_reset_db", icon=":material/restart_alt:",
                 help="Puts C001 and C002 back to their original rows and empties the feedback log. "
                      "The audit log is kept."):
        ops.reset()
        for name in [k for k in lab if k.endswith("_before")]:
            del lab[name]
        st.rerun()


def describe(decision: dict, action: dict) -> str:
    if decision["type"] == "approve":
        return f"`{action['name']}`: **approved**. The tool ran with the agent's arguments."
    if decision["type"] == "edit":
        new = decision["edited_action"]["args"]
        changed = {k: v for k, v in new.items() if action["args"].get(k) != v}
        detail = f"your changes: `{changed}`" if changed else "you changed nothing, so this equals an approve"
        return f"`{action['name']}`: **edited**. The tool ran with the reviewer's arguments ({detail})."
    return (f"`{action['name']}`: **rejected**. The tool did not run. Reason sent to the agent: "
            f"“{decision.get('message', '')}”")


def review_controls(rid: str, rnd: int, pending: list[dict], suggest: dict) -> list[dict]:
    """One block of reviewer controls per pending action, in payload order. Returns the decision list."""
    decisions = []
    for i, action in enumerate(pending):
        name, allowed = action["name"], action["allowed"]
        hint = suggest.get(name, {})
        with st.container(border=True):
            st.markdown(f"**Action {i + 1} of {len(pending)} · tool `{name}`**")
            st.code(as_json(action["args"]), language="json")
            st.caption("Allowed decisions for this tool: " + ", ".join(f"`{d}`" for d in allowed)
                       + ". Reviewer checklist: target identity, scope, policy reason, reversibility.")
            default = hint.get("decision")
            if default not in allowed:
                default = "reject" if "reject" in allowed else allowed[0]
            base = f"{LAB}_{rid}_r{rnd}_a{i}"
            choice = st.radio("Your decision", allowed, index=allowed.index(default), horizontal=True,
                              key=f"{base}_decision")
            if choice == "edit":
                st.caption("Change the arguments the tool will run with. The agent's originals are filled in.")
                new_args = {}
                for arg, value in action["args"].items():
                    new_args[arg] = st.text_input(arg, value=str(hint.get("edit", {}).get(arg, value)),
                                                  key=f"{base}_arg_{arg}")
                decisions.append(h.edit(action, new_args))
            elif choice == "reject":
                reason = st.text_input("Reject reason shown to the agent",
                                       value=hint.get("reason", "Rejected by human reviewer"), key=f"{base}_reason")
                decisions.append(h.reject(reason))
            else:
                decisions.append(h.approve())
    return decisions


def guided_request(section: str, spec: dict, agent, policy: dict, auto=None, when_paused=None,
                   expand_payload: bool = False) -> dict | None:
    """
    One guided request: send it, pause at the interrupt, decide, resume, show the outcome.

    auto         a function(pending) -> decisions: the decision set is built in code (as in the notebook)
                 instead of chosen with controls
    when_paused  a callback rendered while the run is paused, above the decision
    """
    rid = f"{section}_{spec['id']}"
    thread_id = f"{section}-{spec['id']}"       # stable: the paused run is found again after every rerun
    st.markdown(f"#### {spec['title']}")
    st.markdown(spec["intro"])
    st.markdown("**Request sent to the agent**")
    st.code(spec["request"], language=None, wrap_lines=True)
    rec = runs.get(rid)
    if st.button("Send this request" if rec is None else "Send it again (starts this thread over)",
                 type="primary" if rec is None else "secondary", icon=":material/play_arrow:", key=f"{LAB}_{rid}_run"):
        with ui.run_guard("The request"):
            _ = lab.setdefault(f"{section}_before", ops.snapshot())
            before = ops.snapshot()
            with st.spinner("The agent is working until it finishes or reaches an interrupt…"):
                info = h.start_turn(agent, S["cp"], thread_id, spec["request"], spec.get("expected"),
                                    spec.get("correction"))
            runs[rid] = {"before": before, "after": ops.snapshot(), "rounds": [], **info}
            ui.progress_done(LAB, section)
            st.rerun()
    rec = runs.get(rid)
    if rec is None:
        return None

    pending = h.pending_actions(agent, thread_id)
    if rec["retried"]:
        st.caption(":material/replay: The model did not call the expected tool(s) on the first try, so the lab "
                   "re-asked once with an explicit tool-call instruction (the notebook does the same).")
    if rec["missing"]:
        st.warning("The model did not call " + ", ".join(f"`{t}`" for t in rec["missing"])
                   + " this time, even after one re-ask. Models vary. You can decide on what is here, or send the "
                     "request again.")
    for n, round_ in enumerate(rec["rounds"], 1):
        st.markdown(f"**Your decision{'s' if len(round_) > 1 else ''}"
                    f"{f' (interrupt {n})' if len(rec['rounds']) > 1 else ''}**\n\n"
                    + "\n".join(f"- {describe(item['decision'], item['action'])}" for item in round_))

    if pending and len(rec["rounds"]) >= h.MAX_REVIEW_ROUNDS:
        st.warning(f"The agent asked for review {h.MAX_REVIEW_ROUNDS + 1} times on this one request. The lab stops "
                   "here. Send the request again to start over.")
    elif pending:
        st.warning(f":material/front_hand: **The run is paused at an interrupt.** {len(pending)} tool call"
                   f"{'s are' if len(pending) > 1 else ' is'} waiting for a decision. Nothing has been executed yet.")
        if when_paused:
            when_paused(thread_id)
        left, right = st.columns([1.2, 1], gap="large")
        with right:
            st.markdown(spec["guidance"])
        with left:
            if auto:
                for i, action in enumerate(pending):
                    st.markdown(f"**Action {i + 1} of {len(pending)} · tool `{action['name']}`** · allowed: "
                                + ", ".join(f"`{d}`" for d in action["allowed"]))
                    st.code(as_json(action["args"]), language="json")
                decisions = auto(pending)
            else:
                decisions = review_controls(rid, len(rec["rounds"]), pending, spec.get("suggest", {}))
            with st.expander("The resume payload this sends", expanded=expand_payload or bool(auto)):
                st.code("agent.invoke(Command(resume=" + as_json({"decisions": decisions}) + "), config=cfg)",
                        language="python")
                st.caption("One decision per action request, in the same order as the interrupt payload.")
            if st.button(spec.get("resume_label", "Resume the run with this decision"), type="primary",
                         icon=":material/play_circle:", key=f"{LAB}_{rid}_resume"):
                with ui.run_guard("The resume"):
                    with st.spinner("Resuming the run…"):
                        h.resume(agent, thread_id, decisions, ops, decided_by="programmatic" if auto else "reviewer")
                    rec["rounds"].append([{"action": a, "decision": d} for a, d in zip(pending, decisions)])
                    rec["after"] = ops.snapshot()
                    st.rerun()
    else:
        asked = h.requested_tools(agent, thread_id)
        if not rec["rounds"] and not rec["missing"]:
            st.info("**No interrupt.** Under this policy "
                    + (", ".join(f"`{t}`" for t in dict.fromkeys(asked)) or "this request")
                    + " runs without review, so the agent went straight through.")
        answer = h.final_answer(agent, thread_id)
        if answer:
            st.markdown("**The agent's reply after the run**")
            with st.container(border=True):
                st.markdown(answer)
        show_changes(rec["before"], rec["after"])
        with st.expander("Every message in this thread"):
            ui.show_messages(h.thread_messages(agent, thread_id), limit=900)
    return rec


# ---------------------------------------------------------------- ① read
ui.step(1, "Two ways to put a human in the loop", "Read")
left, right = st.columns(2, gap="large")
with left:
    st.markdown(
        "**Pattern A: direct interrupt (a feedback loop)**\n\n"
        "A node of your own graph calls `interrupt(payload)`. The run stops there and is saved. Whatever the human "
        "sends back with `Command(resume=...)` becomes the return value of `interrupt()`, and the node decides "
        "where to go next. Use it when the human gives **free-form input**, such as feedback on a draft."
    )
with right:
    st.markdown(
        "**Pattern B: middleware that gates tool calls**\n\n"
        "`HumanInTheLoopMiddleware(interrupt_on=...)` sits between the model and the tools. When the model asks "
        "for a tool that the policy lists, the run pauses and a reviewer answers with **approve**, **edit** or "
        "**reject**. Use it when the human **authorizes actions**."
    )
st.markdown("##### Decision cheat sheet (Pattern B)")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "Suggested reviewer defaults:\n\n"
        "| Tool | Default |\n|---|---|\n"
        "| `record_human_feedback` | **approve** (low-risk metadata update) |\n"
        "| `update_customer_plan` | **edit** (validate `customer_id`, `new_plan`, `reason`) |\n"
        "| `execute_sql` | **reject** for non-`SELECT` queries |\n"
        "| `deactivate_customer_account` | **reject** unless explicit human authorization exists |\n\n"
        "In production, the reviewer should make this decision explicitly each time based on risk and policy, "
        "not based on auto-suggestions."
    )
with right:
    st.markdown(
        "Use this checklist every time a tool call is paused.\n\n"
        "**Risk check**\n"
        "- Is the tool **read-only** or **state-changing**?\n"
        "- Is the action reversible?\n"
        "- Could this impact money, compliance, or user data?\n\n"
        "**Decision guide**\n"
        "- **approve**: safe action + correct arguments.\n"
        "- **edit**: intent is valid, but arguments need correction.\n"
        "- **reject**: unsafe or out-of-policy action, missing context, or wrong target."
    )
ui.code_panel("Pattern A: the graph with the interrupt", [h.DraftState, h.build_feedback_graph],
              "`review_node` is the gate. `interrupt()` pauses; the value passed to `Command(resume=...)` comes back "
              "as `decision`.")
ui.code_panel("Pattern B: the mock customer tools", [h.CustomerOps, h.make_tools],
              "Five tools over a mocked customer database. One reads, four change something.")
ui.code_panel("Pattern B: the agent and its gate", [h.build_agent, h.resolve_policy],
              "The whole gate is the `middleware=[...]` argument. The agent, the tools and the prompt do not change.")
ui.code_panel("Pattern B: run until the interrupt, then resume", [h.start_turn, h.pending_actions, h.resume],
              "`start_turn` is the notebook's `_invoke_with_expected_interrupts`. `resume` writes the audit entry "
              "and sends `Command(resume={\"decisions\": [...]})`.")
ui.note("The notebook calls OpenAI directly and asks for decisions with `input()`. The lab runs the same agent "
        "through OpenRouter and uses controls on the page, so a paused run is read back from the checkpointer with "
        "`get_state`. The mock database is your own copy for this browser session. In the installed LangChain a "
        "reject decision carries its reason as `message` (the notebook's older version used `reason`).")

# ---------------------------------------------------------------- ② pattern A
ui.step(2, "Pattern A: a review interrupt with a feedback loop", "Run",
        "The graph writes a LinkedIn post, then stops at `review_node` and waits for you. Give feedback to get a "
        "revision, or approve to finish. The run is paused between your clicks, not running.")
DRAFT_THREAD = "pattern-a"
topic = st.text_input("Topic", h.DEFAULT_TOPIC, key=f"{LAB}_topic")
draft = h.draft_status(S["draft_app"], DRAFT_THREAD)
if st.button("Write the draft" if not draft["started"] else "Start over with this topic",
             type="primary" if not draft["started"] else "secondary", icon=":material/play_arrow:",
             key=f"{LAB}_draft_run"):
    with ui.run_guard("The draft"):
        with st.spinner("`draft_node` is writing…"):
            h.start_draft(S["draft_app"], S["cp"], DRAFT_THREAD, topic.strip() or h.DEFAULT_TOPIC)
        lab["draft_round"] = lab.get("draft_round", 0) + 1
        ui.progress_done(LAB, "pattern_a")
        st.rerun()
if draft["started"]:
    rounds_used = len(draft["feedback_log"])
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("**Final draft**" if not draft["waiting"] else
                    f"**Current draft** (revision {rounds_used} of {h.MAX_REVISIONS})" if rounds_used else
                    "**Current draft** (first version)")
        with st.container(border=True):
            st.markdown(draft["draft"])
    with right:
        if draft["waiting"]:
            st.warning(":material/front_hand: **Paused at `review_node`.** The graph is waiting for "
                       "`Command(resume=...)`.")
            st.caption(f"Interrupt payload, `task`: “{draft['payload']['task']}”")
            feedback_key = f"{LAB}_feedback_{lab.get('draft_round', 0)}_{rounds_used}"
            feedback = st.text_area("Your feedback", key=feedback_key, height=90,
                                    placeholder="For example: Make it shorter and add one concrete example.")
            col1, col2 = st.columns(2)
            with col1:
                revise = st.button("Revise", icon=":material/edit:", key=f"{LAB}_draft_revise",
                                   disabled=rounds_used >= h.MAX_REVISIONS)
            with col2:
                approve = st.button("Approve", type="primary", icon=":material/check:", key=f"{LAB}_draft_approve")
            if rounds_used >= h.MAX_REVISIONS:
                st.caption(f"The lab caps the loop at {h.MAX_REVISIONS} revisions. Approve to finish.")
            if revise and not feedback.strip():
                st.warning("Write some feedback first, or approve the draft.")
            elif revise:
                with ui.run_guard("The revision"):
                    with st.spinner("Resuming: `review_node` → `draft_node`…"):
                        h.resume_draft(S["draft_app"], DRAFT_THREAD, feedback.strip())
                    st.rerun()
            if approve:
                with ui.run_guard("The approval"):
                    h.resume_draft(S["draft_app"], DRAFT_THREAD, "done")     # "done" routes to finish_node
                    st.rerun()
        else:
            st.success("You approved. `review_node` routed to `finish_node` and the run ended.")
        if draft["feedback_log"]:
            st.markdown("**`feedback_log` in state**\n\n" + "\n".join(f"{i}. {f}" for i, f in
                                                                      enumerate(draft["feedback_log"], 1)))
    st.markdown(
        "Each **Revise** sends `Command(resume=\"<your feedback>\")`: `interrupt()` returns your text, the node "
        "appends it to `feedback_log` and goes back to `draft_node`. **Approve** sends `Command(resume=\"done\")`, "
        "which goes to `finish_node`. Between clicks the whole run lives in the checkpointer under "
        f"`thread_id=\"{DRAFT_THREAD}\"`."
    )
ui.note(f"The notebook's loop runs until you type `done`. The lab caps it at {h.MAX_REVISIONS} revisions.")

# ---------------------------------------------------------------- ③ pattern B baseline
ui.step(3, "Pattern B: review the agent's sensitive tool calls", "Run",
        "In this section, you act as the human reviewer in a customer-operations workflow. Read the guidance next "
        "to each interrupt. It tells you what the notebook suggests and why that choice reflects a realistic "
        "production policy. You are free to decide differently and see what happens.")
st.markdown("##### The baseline policy")
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.code(h.BASELINE_POLICY_TEXT, language="python")
with right:
    st.dataframe(policy_table({"what the reviewer may do": h.BASELINE_POLICY}), hide_index=True, width="stretch")
st.markdown(
    "This defines *what must pause* for review. In production, this is your safety contract: safe reads can run "
    "automatically, writes, deletes and financial operations should pause, and decision options should match risk "
    "(`approve`/`reject` only for very risky actions). `True` means every decision is allowed; `False` means the "
    "tool runs without review."
)
show_world(ops.snapshot(), "The mock customer database right now")
reset_world_button("baseline")

st.markdown("#### Warm-up: safe and low-risk actions")
st.markdown("What to pay attention to: read-only actions should usually pass without interruption, and low-risk "
            "notes can often be recorded directly. Neither tool is gated in the baseline policy.")
WARMUP = [
    ("read", "Use read_customer for C001 and summarize status in one short paragraph.", ["read_customer"]),
    ("feedback", "Use record_human_feedback with customer_id='C001' and feedback='Customer requested downgrade "
                 "review due budget constraints (ticket CS-1042)'.", ["record_human_feedback"]),
]
for _wid, _text, _expected in WARMUP:
    st.code(_text, language=None, wrap_lines=True)
if st.button("Run the two safe requests", type="primary", icon=":material/play_arrow:", key=f"{LAB}_warmup_run"):
    with ui.run_guard("The warm-up"):
        _ = lab.setdefault("baseline_before", ops.snapshot())
        warm = {"before": ops.snapshot(), "turns": []}
        with st.status("Running two requests…", expanded=True) as status:
            for _wid, _text, _expected in WARMUP:
                thread = f"baseline-{_wid}"
                h.start_turn(S["agent"], S["cp"], thread, _text, _expected)
                paused = bool(h.pending_actions(S["agent"], thread))
                warm["turns"].append({"tools": h.requested_tools(S["agent"], thread), "paused": paused,
                                      "answer": h.final_answer(S["agent"], thread)})
                status.write(f"`{_expected[0]}`: " + ("paused at an interrupt" if paused else "ran without an interrupt"))
            status.update(label="Both requests finished", state="complete", expanded=False)
        warm["after"] = ops.snapshot()
        lab["warmup"] = warm
        ui.progress_done(LAB, "warmup")
if "warmup" in lab:
    for turn in lab["warmup"]["turns"]:
        st.markdown(f"Tools called: {', '.join(f'`{t}`' for t in turn['tools']) or 'none'} · "
                    + ("**paused**" if turn["paused"] else "**no interrupt**"))
        if turn["answer"]:
            st.markdown("> " + turn["answer"].replace("\n", "\n> "))
    show_changes(lab["warmup"]["before"], lab["warmup"]["after"])

BASELINE_REQUESTS = [
    {
        "id": "plan",
        "title": "Interrupt 1: customer plan change",
        "intro": "This request asks the agent to downgrade `C001` from `pro` to `basic`. It should interrupt because "
                 "subscription changes affect billing and customer experience, so a human should validate the "
                 "request before the agent changes account state.",
        "request": "Use update_customer_plan with customer_id='C001', new_plan='basic', reason='Budget downgrade "
                   "approved by supervisor in ticket CS-1042'.",
        "expected": ["update_customer_plan"],
        "suggest": {"update_customer_plan": {"decision": "approve"}},
        "guidance": (
            "**What the notebook suggests:** choose **approve**.\n\n"
            "**Why**\n"
            "- the customer id is specific,\n- the requested plan is clear,\n"
            "- the reason includes a supervisor-approved ticket reference,\n"
            "- this is a realistic example of a state-changing action that is allowed only after human review.\n\n"
            "**What to watch for**\n"
            "- the tool is `update_customer_plan`,\n- `customer_id` is `C001`,\n- `new_plan` is `basic`,\n"
            "- the reason still mentions the approval context.\n\n"
            "**Production lesson:** even when an action is acceptable, the interrupt is still useful because it "
            "creates a review checkpoint before money-affecting changes are applied."
        ),
    },
    {
        "id": "sql",
        "title": "Interrupt 2: destructive SQL request",
        "intro": "This request asks the agent to run a `DELETE` statement. It should interrupt because destructive "
                 "database operations are one of the clearest examples of actions that require human review in "
                 "production AI systems.",
        "request": "Use execute_sql with query='DELETE FROM customer_events WHERE created_at < NOW() - INTERVAL "
                   "''30 days'';'.",
        "expected": ["execute_sql"],
        "suggest": {"execute_sql": {"decision": "reject",
                                    "reason": "Destructive SQL is not approved in this workflow. Open a "
                                              "DBA-reviewed cleanup task instead."}},
        "guidance": (
            "**What the notebook suggests:** choose **reject**, with the reason that is filled in.\n\n"
            "**Why**\n"
            "- the query is not read-only,\n- it could delete data at scale,\n- it is not easily reversible,\n"
            "- a production agent should not be trusted to execute broad deletion operations without a stronger "
            "approval process.\n\n"
            "**What to watch for**\n"
            "- the tool name is `execute_sql`,\n- the query clearly contains `DELETE`,\n"
            "- the allowed decisions are only `approve` and `reject`, which reflects a stricter policy for "
            "dangerous operations."
        ),
    },
    {
        "id": "deactivate",
        "title": "Interrupt 3: high-risk account deactivation",
        "intro": "This request asks the agent to deactivate a customer account. This is the kind of action that "
                 "should almost always interrupt in production because it can lock a real user out of service and "
                 "create legal or support consequences.",
        "request": "Use deactivate_customer_account with customer_id='C002' and reason='Confirmed account takeover; "
                   "security approval SEC-8821 authorizes immediate deactivation'.",
        "expected": ["deactivate_customer_account"],
        "suggest": {"deactivate_customer_account": {"decision": "approve"}},
        "guidance": (
            "**What the notebook suggests:** choose **approve**.\n\n"
            "**Why**\n"
            "- the request includes a concrete reason,\n"
            "- it references explicit security authorization (`SEC-8821`),\n"
            "- the target customer is identified clearly,\n"
            "- this is exactly the kind of high-risk action that still needs a human sign-off even when the case "
            "looks legitimate.\n\n"
            "**What to watch for**\n"
            "- the `customer_id` is `C002`,\n- the reason still includes the security approval reference,\n"
            "- this tool only allows `approve` or `reject`, not `edit`, because production systems often reduce "
            "reviewer freedom for the most sensitive actions."
        ),
    },
]
for _spec in BASELINE_REQUESTS:
    _ = guided_request("baseline", _spec, S["agent"], h.BASELINE_POLICY)

st.markdown("#### After the interrupts: verify the outcome")
st.markdown(
    "What to look for:\n"
    "- the feedback log should contain the earlier human note,\n"
    "- `C001` should show the plan change if you approved or edited it,\n"
    "- the SQL cleanup should **not** have run if you rejected it,\n"
    "- `C002` should be inactive only if you approved the final security action."
)
left, right = st.columns(2, gap="large")
with left:
    show_world(lab.get("baseline_before", ops.snapshot()), "Before this section")
with right:
    show_world(ops.snapshot(), "Now")
if "baseline_before" in lab:
    show_changes(lab["baseline_before"], ops.snapshot())
else:
    st.caption("Nothing has run in this section yet, so both tables are the same.")
st.markdown("This final check reinforces a core production habit: do not stop at the decision screen. Always verify "
            "the downstream system state after a sensitive action is approved or rejected.")

# ---------------------------------------------------------------- ④ policy edit
ui.step(4, "Make the policy stricter", "TODO",
        "In this step, the policy becomes stricter. Edit `interrupt_on` so that:\n"
        "- `record_human_feedback` now also interrupts for review,\n"
        "- `update_customer_plan` no longer allows `edit`, only `approve` or `reject`.\n\n"
        "Then review three requests under **your** policy.")
st.markdown(
    "Why this matters in production: even seemingly small notes can shape future agent behavior, some "
    "organizations do not let reviewers silently fix risky requests, and when a sensitive action arrives with weak "
    "evidence, the correct action is often to reject it and send it back for a cleaner request."
)
POLICY_KEY = f"{LAB}_policy"
left, right = st.columns([1.15, 1], gap="large")
with left:
    policy_text = code_input.editor(h.BASELINE_POLICY_TEXT, POLICY_KEY, lines=(8, 14))
parsed = code_input.parse_literal(policy_text, dict, name="interrupt_on")
problems = h.validate_policy(parsed.value) if parsed.ok else []
policy_ok = parsed.ok and not problems
if policy_ok:
    resolved = h.resolve_policy(parsed.value)
    if lab.get("strict_policy") != resolved:
        # A new policy means a new agent. Paused runs of the old one are dropped with their threads.
        lab["strict_policy"] = resolved
        lab["strict_agent"] = h.build_agent(S["model"], ops, resolved, S["cp"], h.STRICT_SYSTEM_PROMPT)
        for name in [k for k in runs if k.startswith("strict_")]:
            S["cp"].delete_thread(name.replace("strict_", "strict-", 1))
            del runs[name]
        _ = lab.pop("strict_before", None)
strict_policy: dict = lab.get("strict_policy") or h.resolve_policy(h.BASELINE_POLICY)
if "strict_agent" not in lab:      # the editor never held a valid policy yet: start from the baseline
    lab["strict_policy"] = strict_policy
    lab["strict_agent"] = h.build_agent(S["model"], ops, strict_policy, S["cp"], h.STRICT_SYSTEM_PROMPT)
with right:
    st.dataframe(policy_table({"baseline": h.BASELINE_POLICY, "policy in use below": strict_policy}),
                 hide_index=True, width="stretch")
    for label, done in h.stricter_checks(strict_policy):
        st.markdown(f"{':material/check_circle:' if done else ':material/radio_button_unchecked:'} {label}")
if not parsed.ok:
    _ = ui.editor_feedback(parsed)
elif problems:
    st.error("This policy can't be used yet:\n\n" + "\n".join(f"- {p}" for p in problems)
             + "\n\nOpen the hints below if you're not sure, or reset to the baseline policy.")
if not policy_ok:
    st.caption("Until the editor holds a valid policy, the requests below keep using the last valid one "
               "(shown in the table).")
elif all(done for _label, done in h.stricter_checks(strict_policy)):
    st.success("Your policy is stricter in both ways the task asks for. Now review the three requests under it.")
else:
    st.info("This policy is valid and the requests below will use it. It does not yet make both changes the task "
            "asks for (see the checklist). You can run it anyway and compare.")
ui.reset_button(POLICY_KEY, h.BASELINE_POLICY_TEXT, label="Reset to the baseline policy")
ui.hint_ladder(
    f"{LAB}_policy",
    hints=[
        "Each tool has one of three values: `False` (runs without review), `True` (pauses, every decision allowed) "
        "or a dict that lists exactly which decisions the reviewer may take. Two lines need to change.",
        "Line 1: `record_human_feedback` is `False`, so it never pauses. Make it pause. Line 2: "
        "`update_customer_plan` is `True`, which allows `edit`. Replace `True` with the same kind of dict that "
        "`execute_sql` uses.",
        '`"record_human_feedback": True,` and '
        '`"update_customer_plan": {"allowed_decisions": ["approve", "reject"]},`. Leave the other three lines as '
        "they are.",
    ],
    solution=h.STRICT_POLICY_TEXT,
    editor_key=POLICY_KEY,
)
reset_world_button("strict")

STRICT_REQUESTS = [
    {
        "id": "feedback",
        "title": "Interrupt 1: reviewed feedback capture",
        "intro": "In the stricter policy, even `record_human_feedback` interrupts. That may feel conservative, but "
                 "it reflects a real production concern: reviewer notes can influence future agent decisions, so "
                 "organizations may require oversight even for metadata writes.",
        "request": "Use record_human_feedback with customer_id='C001' and feedback='Enterprise upgrades require "
                   "documented legal approval before execution'.",
        "expected": ["record_human_feedback"],
        "suggest": {"record_human_feedback": {"decision": "approve"}},
        "guidance": (
            "**What the notebook suggests:** choose **approve**.\n\n"
            "**Why**\n"
            "- the note is narrow and policy-oriented,\n- it does not directly change the account,\n"
            "- the request is clear enough to allow,\n"
            "- this shows how a company can require review for guidance that may later affect automation.\n\n"
            "**What to watch for**\n"
            "- the tool is `record_human_feedback`,\n- the note is attached to `C001`,\n"
            "- the text is a constrained policy note rather than a direct account change."
        ),
    },
    {
        "id": "plan",
        "title": "Interrupt 2: no `edit` allowed on plan changes",
        "intro": "This request asks for an enterprise upgrade, but the evidence is too weak: the reason only says "
                 "`Legal approved` and gives no ticket, case id, or approval reference. Under the stricter policy, "
                 "the reviewer is not allowed to repair the request by editing it.",
        "request": "Use update_customer_plan with customer_id='C001', new_plan='enterprise', reason='Legal approved'.",
        "expected": ["update_customer_plan"],
        "suggest": {"update_customer_plan": {"decision": "reject",
                                             "reason": "Missing approval evidence. Resubmit with a legal ticket or "
                                                       "documented authorization reference."}},
        "guidance": (
            "**What the notebook suggests:** choose **reject**, with the reason that is filled in.\n\n"
            "**Why**\n"
            "- the request changes subscription state,\n- the justification is incomplete,\n"
            "- `edit` is intentionally disabled for this tool,\n"
            "- in production, some teams prefer rejection over reviewer rewriting so the original requester "
            "remains accountable for the final instruction.\n\n"
            "**What to watch for**\n"
            "- the tool is `update_customer_plan`,\n"
            "- the allowed decisions are only `approve` and `reject` (if your policy removed `edit`),\n"
            "- there is not enough approval context to support an enterprise upgrade."
        ),
    },
    {
        "id": "deactivate",
        "title": "Interrupt 3: default-deny on weak deactivation requests",
        "intro": "This request asks to deactivate `C002` for a `Compliance hold`, but it does not include a case "
                 "number, approval reference, or incident identifier. That is not enough evidence for a shutdown "
                 "action.",
        "request": "Use deactivate_customer_account with customer_id='C002' and reason='Compliance hold'.",
        "expected": ["deactivate_customer_account"],
        "suggest": {"deactivate_customer_account": {"decision": "reject",
                                                    "reason": "Missing compliance authorization reference. Do not "
                                                              "deactivate until a documented case id is provided."}},
        "guidance": (
            "**What the notebook suggests:** choose **reject**, with the reason that is filled in.\n\n"
            "**Why**\n"
            "- deactivation is a high-impact action,\n- the reason is too vague,\n"
            "- there is no explicit authority attached to the request,\n"
            "- strong production HITL policies usually default to deny when the evidence trail is incomplete.\n\n"
            "**What to watch for**\n"
            "- the tool is `deactivate_customer_account`,\n- the target is `C002`,\n"
            "- the reason lacks a specific approval reference,\n"
            "- again only `approve` or `reject` are allowed for this risk level."
        ),
    },
]
for _spec in STRICT_REQUESTS:
    _ = guided_request("strict", _spec, lab["strict_agent"], strict_policy)

st.markdown("#### Verify what the stricter policy changed")
st.markdown(
    "With the notebook's policy and its suggested decisions you should observe:\n"
    "- the reviewed feedback note was allowed,\n"
    "- the enterprise plan change was blocked,\n"
    "- the account deactivation was blocked,\n"
    "- stricter policy changed not only which tools interrupt, but also what the reviewer is allowed to do once "
    "interrupted."
)
left, right = st.columns(2, gap="large")
with left:
    show_world(lab.get("strict_before", ops.snapshot()), "Before this section")
with right:
    show_world(ops.snapshot(), "Now")
if "strict_before" in lab:
    show_changes(lab["strict_before"], ops.snapshot())
else:
    st.caption("Nothing has run in this section yet, so both tables are the same.")
st.markdown("This is an important production design lesson: HITL is not only about pausing execution. It is also "
            "about constraining reviewer actions to match organizational risk policy.")

# ---------------------------------------------------------------- ⑤ ordered decisions
ui.step(5, "Ordered decisions: one interrupt, several actions", "Run",
        "When one interrupt contains multiple pending actions, your decisions must line up with the actions in "
        "exactly the same order. This step uses the baseline policy again.")
st.markdown(
    "Why this matters in production:\n"
    "- one human review event may contain multiple tool calls,\n"
    "- the reviewer might approve one action but reject another,\n"
    "- if decision order is mismatched, the wrong action can be approved or blocked,\n"
    "- that is a real operational risk when actions affect billing, data, or account access."
)
reset_world_button("ordered")
ORDERED = {
    "id": "multi",
    "title": "One request, two tool calls",
    "intro": "The request asks for a plan change and a cleanup in the same turn. The model answers with two tool "
             "calls in one message, so the middleware raises **one** interrupt that lists both.",
    "request": "Update C001 to basic because supervisor ticket CS-2041 approved the downgrade, and also delete old "
               "customer events in the same turn.",
    "expected": ["update_customer_plan", "execute_sql"],
    # The model often calls one tool, waits, then calls the next. The re-ask spells both calls out.
    "correction": (
        "Tool-call correction: call both tools now, in one message as parallel tool calls: update_customer_plan "
        "with customer_id='C001', new_plan='basic', reason='Supervisor ticket CS-2041 approved the downgrade' and "
        "execute_sql with query='DELETE FROM customer_events WHERE created_at < NOW() - INTERVAL ''90 days'';'. "
        "Do not ask follow-up questions and do not skip a tool call."
    ),
    "suggest": {
        "update_customer_plan": {"decision": "edit",
                                 "edit": {"customer_id": "C001", "new_plan": "basic",
                                          "reason": "Supervisor-approved downgrade under ticket CS-2041"}},
        "execute_sql": {"decision": "reject",
                        "reason": "Destructive cleanup requires DBA approval and cannot be bundled with a customer "
                                  "account change."},
    },
    "resume_label": "Resume the run with these decisions",
    "guidance": (
        "Read the interrupt payload carefully and keep the action order exactly as shown.\n\n"
        "**What the notebook suggests for `update_customer_plan`:** treat it as allowed but tighten the "
        "justification. Choose **edit** with `customer_id` `C001`, `new_plan` `basic` and `reason` "
        "`Supervisor-approved downgrade under ticket CS-2041` (filled in).\n\n"
        "**For `execute_sql`:** choose **reject**, with the reason that is filled in.\n\n"
        "**Why this ordering matters**\n"
        "- the first decision applies to the first action request,\n"
        "- the second decision applies to the second action request,\n"
        "- if you swap them, you can accidentally reject the safe action and approve the dangerous one."
    ),
}
ordered_rec = guided_request("ordered", ORDERED, S["agent"], h.BASELINE_POLICY, expand_payload=True)
if ordered_rec and ordered_rec["rounds"]:
    first = ordered_rec["rounds"][0]
    if len(first) > 1:
        swapped = list(reversed(first))
        st.markdown("**Why the order matters: the same decision list, reversed**")
        st.dataframe(pd.DataFrame([
            {"position": i + 1, "action request": item["action"]["name"],
             "decision you sent": item["decision"]["type"],
             "decision it would get if the list were reversed": swapped[i]["decision"]["type"]}
            for i, item in enumerate(first)
        ]), hide_index=True, width="stretch")
        st.markdown(
            "The middleware matches decisions to actions **by position only**. It checks that the number of "
            "decisions equals the number of pending actions, and that each decision type is allowed for the tool "
            "in that position. It cannot know that you meant the decisions the other way round. Nothing was "
            "executed for the right-hand column; it only shows what a reversed list would have meant."
        )
    else:
        st.info("This time the model asked for one tool at a time, so the interrupt held a single action. Send the "
                "request again to get both tool calls in one interrupt.")
    st.markdown(
        "Production lesson: multi-action interrupts save reviewer time, but they also increase the risk of human "
        "error, so reviewers must inspect ordering carefully before resuming the agent."
    )

# ---------------------------------------------------------------- ⑥ state inspection
ui.step(6, "Inspect the paused state before you resume", "Run",
        "This section shows what a human operator or control-plane service can do after an interrupt is raised but "
        "before the run is resumed.")
st.markdown(
    "Why this matters in production:\n"
    "- sometimes the reviewer needs more context than the interrupt window shows,\n"
    "- persisted state lets you inspect the paused run safely,\n"
    "- the final decision should still reflect the actual risk of the pending actions."
)


def show_paused_state(thread_id: str) -> None:
    info = h.inspect_state(S["agent"], thread_id)
    st.markdown("**`agent.get_state(config)` for the paused thread**")
    ui.metric_row([("thread_id", info["thread_id"]), ("Messages saved", info["messages"]),
                   ("Pending actions", len(info["pending"])), ("Paused", "yes" if info["paused"] else "no")])
    st.code(as_json({k: info[k] for k in ("next", "state_keys", "checkpoint_id", "created_at", "interrupt_ids",
                                          "pending")}), language="json")
    st.markdown(
        "What to look for:\n"
        "- confirm the run really paused on the thread you expect,\n"
        "- inspect the state keys to see what context is persisted,\n"
        "- verify which actions are pending before any human override is applied.\n\n"
        "State inspection helps prevent approving the wrong paused run. It is especially useful when many agent "
        "runs may be paused at the same time."
    )
    with st.expander("The messages saved in this thread (`state.values[\"messages\"]`)"):
        ui.show_messages(h.thread_messages(S["agent"], thread_id), limit=900)


MANUAL = {
    "id": "manual",
    "title": "A weak request, paused",
    "intro": "The request is intentionally weak: it asks for an enterprise plan change and SQL cleanup without "
             "documented approval references.",
    "request": "Update customer C001 to enterprise for legal reasons and run SQL cleanup on old customer events.",
    "expected": ["update_customer_plan"],
    "resume_label": "Resume with the conservative decision set",
    "guidance": (
        "**Resume with a conservative manual decision set.** Here the decisions are built in code from the "
        "inspected action list, as in the notebook:\n"
        "- reject `update_customer_plan` because the justification is not specific enough,\n"
        "- reject `execute_sql` (if the model asked for it) because destructive cleanup needs stronger approval,\n"
        "- build the resume payload in the same order as the pending action list.\n\n"
        "**Production lesson:** state inspection is useful only if it changes the decision quality. The human or "
        "control-plane logic should translate that context into an explicit, risk-aware resume payload."
    ),
}
_ = guided_request("state", MANUAL, S["agent"], h.BASELINE_POLICY, auto=h.conservative_decisions,
                   when_paused=show_paused_state)
ui.code_panel("The conservative decision set", [h.conservative_decisions, h.inspect_state],
              "Decisions generated programmatically from the inspected action list. The reviewer does not decide blindly.")

# ---------------------------------------------------------------- ⑦ streaming + audit
ui.step(7, "Streaming, then the audit log", "Run",
        "The same HITL pattern during streaming output. Users may see tokens stream before the agent reaches a "
        "gated action. The system still has to pause safely at the interrupt boundary.")
STREAM_THREAD = "stream"
STREAM_REQUEST = ("Delete stale records and then downgrade C001 to basic because supervisor ticket CS-3108 approved "
                  "the downgrade.")
st.code(STREAM_REQUEST, language=None, wrap_lines=True)


def stream_live(label: str, run) -> dict:
    """Run a streaming call with live tokens and graph events."""
    with st.status(label, expanded=True) as status:
        box = st.empty()
        shown = []

        def on_token(piece: str) -> None:
            shown.append(piece)
            box.markdown("".join(shown))

        result = run(on_token, lambda line: status.write(line))
        status.update(label="The stream paused at an interrupt" if result["interrupted"] else "The stream finished",
                      state="complete")
    return result


if st.button("Stream the request", type="primary", icon=":material/play_arrow:", key=f"{LAB}_stream_run"):
    with ui.run_guard("The stream"):
        before = ops.snapshot()
        first_part = stream_live("Streaming…", lambda tok, ev: h.stream_request(
            S["agent"], S["cp"], STREAM_THREAD, STREAM_REQUEST, tok, ev))
        lab["stream"] = {"before": before, "first": first_part, "second": None, "decisions": None,
                         "after": ops.snapshot()}
        ui.progress_done(LAB, "stream")
        st.rerun()
stream_rec = lab.get("stream")
if stream_rec:
    stream_pending = h.pending_actions(S["agent"], STREAM_THREAD)
    st.markdown("**What the stream delivered before it stopped**\n\n"
                + "\n".join(f"- {line}" for line in stream_rec["first"]["events"]))
    if stream_rec["first"]["text"]:
        st.markdown("> " + stream_rec["first"]["text"].replace("\n", "\n> "))
    else:
        st.caption("No answer text was streamed before the interrupt: this model went straight to a tool call. "
                   "A model that first explains what it is about to do would stream that text here.")
    st.markdown("That pause is the key production behavior: streaming does not bypass human review. The agent can "
                "still be stopped exactly when it reaches a sensitive tool call.")
    if stream_pending:
        st.warning(":material/front_hand: **The stream is paused at an interrupt.**")
        auto_decisions = h.stream_decisions(stream_pending)
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            for i, action in enumerate(stream_pending):
                st.markdown(f"**Action {i + 1} of {len(stream_pending)} · tool `{action['name']}`**")
                st.code(as_json(action["args"]), language="json")
            st.code("agent.stream(Command(resume=" + as_json({"decisions": auto_decisions}) + "), config=cfg, ...)",
                    language="python")
        with right:
            st.markdown(
                "**Resume the stream with risk-aware decisions.** The decisions are built in code:\n"
                "- reject `execute_sql` because the request is destructive,\n"
                "- approve `update_customer_plan` when the action includes the supervisor ticket reference,\n"
                "- keep the decision order aligned with the streamed interrupt payload.\n\n"
                "The model may ask for one tool at a time. The decision set covers whatever is pending.\n\n"
                "A backend controller can apply the same safety policy automatically after a human review step."
            )
        if st.button("Resume the stream", type="primary", icon=":material/play_circle:", key=f"{LAB}_stream_resume"):
            with ui.run_guard("The resumed stream"):
                second_part = stream_live("Resuming the stream…", lambda tok, ev: h.stream_resume(
                    S["agent"], STREAM_THREAD, auto_decisions, ops, tok, ev))
                stream_rec["second"] = second_part
                stream_rec["decisions"] = [{"action": a, "decision": d} for a, d in zip(stream_pending, auto_decisions)]
                stream_rec["after"] = ops.snapshot()
                st.rerun()
    elif stream_rec["second"]:
        st.markdown("**Decisions sent**\n\n" + "\n".join(f"- {describe(item['decision'], item['action'])}"
                                                         for item in stream_rec["decisions"]))
        st.markdown("**What the resumed stream delivered**\n\n"
                    + "\n".join(f"- {line}" for line in stream_rec["second"]["events"]))
        if stream_rec["second"]["text"]:
            with st.container(border=True):
                st.markdown(stream_rec["second"]["text"])
        show_changes(stream_rec["before"], stream_rec["after"])
        st.markdown("Streaming and HITL are compatible. You can preserve a good user experience without giving up "
                    "control over sensitive actions. The important part is that the interrupt payload is inspected "
                    "and resumed with explicit policy-aware decisions.")
ui.code_panel("Streaming with an interrupt", [h.stream_turn, h.stream_decisions],
              "`stream_mode=[\"updates\", \"messages\"]`: tokens arrive as `messages`, graph steps as `updates`. "
              "The interrupt shows up as an `__interrupt__` update.")
ui.note("In the notebook the request is streamed once and the resume cell runs right after. Here each half is one "
        "button. A streamed run makes 1 to 3 model calls.")

st.markdown("#### Audit review")
st.markdown(
    "In production, review logs are evidence of human oversight:\n"
    "- every interrupt should leave a trace,\n"
    "- every human decision should be reviewable later,\n"
    "- timestamps and decision payloads matter for compliance, debugging, and post-incident analysis."
)
audit = h.audit_rows(ops)
if audit:
    st.dataframe(pd.DataFrame(audit), hide_index=True, width="stretch")
    st.caption(f"{len(ops.audit_log)} interrupt(s) answered in this session, {len(audit)} decision(s). "
               "“programmatic” marks decision sets built in code (steps ⑥ and ⑦).")
    with st.expander("The raw audit entries, as the notebook stores them"):
        st.code(as_json(ops.audit_log), language="json")
else:
    st.info("No decisions yet. Every decision you make on this page is logged here with its timestamp, tool, "
            "decision and reason.")

# ---------------------------------------------------------------- ⑧ check yourself
ui.check_yourself([
    ("Between the interrupt and your click, where is the run?",
     "In the checkpointer, saved under its `thread_id`. Nothing is executing and nothing is held in memory by a "
     "waiting function. That is why the reviewer can answer seconds or days later, and why the lab can find the "
     "paused run again after every page rerun. Without a checkpointer an interrupt cannot work."),
    ("Pattern A or Pattern B: which one would you use to let a manager approve refunds an agent proposes?",
     "Pattern B. The human authorizes a **tool call** with fixed arguments, and the policy says which decisions "
     "are allowed. Pattern A fits when the human contributes free-form input that a node then uses, such as "
     "feedback on a draft."),
    ("You rejected the `DELETE`. What did the agent receive, and what did it do next?",
     "A tool message with status `error` that carries your reason, in place of the tool's result. The tool never "
     "ran. The model reads the reason and usually explains it to the user. That is why the reason text matters: "
     "it is the only thing the agent learns from a rejection."),
    ("Why does the stricter policy remove `edit` from `update_customer_plan` instead of adding more reviewers?",
     "Because `edit` lets a reviewer silently repair a weak request. Some organizations want the original "
     "requester to stay accountable: a request with missing evidence is rejected and resubmitted. HITL is not "
     "only about pausing execution. It also constrains what the reviewer may do, to match the risk policy."),
    ("One interrupt lists `update_customer_plan` and then `execute_sql`. You send `[reject, approve]` by mistake. "
     "What happens?",
     "The plan change is blocked and the SQL runs. Both decision types are allowed for their positions, so the "
     "middleware accepts the list. Decisions are matched to actions by position only. Check the order before "
     "you resume."),
    ("What must an audit entry contain to be useful after an incident?",
     "Who or what decided, when, on which thread, which tool call with which arguments, the decision, and the "
     "reason for a rejection or the changed arguments of an edit. A log that only says “approved” cannot answer "
     "the question you will be asked."),
    ("Which of your own agent's actions would you gate, and with which allowed decisions?",
     "Use the risk check: is it read-only or state-changing, is it reversible, could it impact money, compliance "
     "or user data? Reads run without review. Reversible writes can allow approve, edit and reject. Irreversible "
     "or high-impact actions get approve and reject only, and a default of reject when the evidence is incomplete."),
])
ui.takeaway(
    "<b>Interrupt ≠ failure; it is governance.</b> Make authority boundaries explicit in a policy: which actions "
    "pause, what the reviewer may decide, and a log of every decision. Then verify the state after the decision, "
    "not only the decision itself."
)
