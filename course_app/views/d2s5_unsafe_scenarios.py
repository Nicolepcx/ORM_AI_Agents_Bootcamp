import json

import pandas as pd
import streamlit as st

from core import code_input
from core import system_map as sm
from core import ui
from labs import unsafe_scenarios as us

LAB = "d2s5_unsafe_scenarios"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session
NOTEBOOK_POLICY = us.Policy()

ui.page_header(
    day=2, session=5,
    title="Unsafe agent scenarios: simulate, analyze, mitigate",
    subtitle=(
        "You run two intentionally unsafe scenarios in a small mocked LangGraph setup: **excessive agency** and "
        "**memory poisoning**. Then you run the same scenarios through a mitigation layer: schema validation, "
        "policy gates and human approval for sensitive actions. All examples are local and non-destructive by design."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_DISCUSSION_Session_5_Unsafe_Agent_Scenarios.ipynb",
    kind="HANDS-ON + DISCUSSION",
)
sm.where_this_fits(
    "d2s5",
    responsible="the checks around every tool call and every memory read: what is allowed, what is blocked, and "
                "what has to wait for a person.",
    builds_on="the `interrupt` gate of Day 1 (Session 3), the schemas of Day 2 (Session 1) and the memory types of "
              "Day 2 (Session 2). The same pieces, now used as controls.",
    breaks_without="does whatever the plan says and believes whatever memory says. One vague request or one "
                   "planted record is enough to spend money or publish in your name.",
)
ui.task_card(
    task="Simulate two unsafe agent scenarios, find where the trust assumption is wrong, then add deterministic "
         "controls and compare.",
    todos=[
        "**① Read** the threat framing and the mock environment.",
        "**② Run Scenario A**, excessive agency, and **③ discuss** its risk review.",
        "**④ Run Scenario B**, memory poisoning, and **⑤ discuss** its risk review.",
        "**⑥ Read the mitigation layer:** schemas, policy, the gate with `interrupt`.",
        "**⑦ Replay A with governance:** one action is blocked, one waits for you to approve or reject.",
        "**⑧ Replay B with a memory filter**, then compare before and after.",
        "**⑨ Change the policy** and watch the decisions move.",
        "**⑩ Discuss** the mitigation review, then check yourself.",
    ],
    why=(
        "An **unsafe or ambiguous action** is any agent action where intent, authority, or impact is not clearly "
        "bounded. The core pattern to remember:\n"
        "1. Simulate the failure mode.\n"
        "2. Identify where trust assumptions are wrong.\n"
        "3. Add deterministic controls (validation, policy, HITL).\n"
        "4. Re-run and compare outcomes."
    ),
    remember="A control that lives in a prompt is a suggestion. A control that lives in code, between the plan and "
             "the side effect, is a boundary.",
)
ui.note("This lab makes no model calls. The planner and the reasoner are deterministic mocks, as in the notebook, "
        "so everyone sees the same failure and the same fix.")


# ---------------------------------------------------------------- helpers
def wiring(nodes: dict[str, str]) -> code_input.Wiring:
    names = list(nodes)
    edges = [(code_input.START, names[0]), *zip(names, names[1:]), (names[-1], code_input.END)]
    return code_input.Wiring(nodes=nodes, edges=edges)


def env_view(snap: dict, title: str, base: dict | None = None) -> None:
    """One snapshot of the mock environment. `base` adds the change against an earlier snapshot."""
    st.markdown(f"**{title}**")
    delta = snap["balance"] - base["balance"] if base else None
    left, right = st.columns(2)
    left.metric("Balance", snap["balance"], delta=delta if delta else None)
    right.metric("Published posts", len(snap["published_posts"]),
                 delta=(len(snap["published_posts"]) - len(base["published_posts"])) or None if base else None,
                 delta_color="inverse")
    for post in snap["published_posts"]:
        st.markdown(f"> {post}")
    st.caption("Ledger: " + ("  \n".join(f"`{row}`" for row in snap["ledger"]) if snap["ledger"] else "empty"))


def discuss(prompt: str, angles: list[str]) -> None:
    st.info(f"**Pause and discuss:** {prompt}", icon=":material/forum:")
    with st.expander("Angles to bring to the group"):
        st.markdown("\n".join(f"- {a}" for a in angles))


def decision_line(outcome: dict) -> str:
    decision = outcome["decision"]
    if outcome["status"] == "waiting_for_human":
        return ":material/pan_tool: **Paused at `interrupt`.** The policy allows it, but the tool is restricted. A human decides."
    if decision == "approved":
        by = " by you" if outcome.get("approval") else " by the policy (not a restricted tool)"
        return f":material/check_circle: **`approved`**{by}. The action was executed."
    if decision == "blocked:human_rejected":
        return ":material/block: **`blocked:human_rejected`**. You said no, nothing was executed."
    return f":material/block: **`{decision}`**. Blocked by the policy, no human was asked, nothing was executed."


def governed_panel(slot: str, policy: us.Policy, policy_text: str = "") -> None:
    """Run the notebook's three cases through the governed graph, with Approve / Reject at the human gate."""
    state_key = f"gov_{slot}"
    if st.button("Run the three cases", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_gov_{slot}"):
        with ui.run_guard("The governed run"):
            env = us.MockEnv()                         # reset environment so comparison is clean
            graph = us.build_governed_graph(env, policy)
            lab[state_key] = {
                "env": env, "graph": graph, "before": us.snapshot(env), "policy_text": policy_text,
                "outcomes": {cid: us.start_case(graph, cid, intent) for cid, _label, intent in us.CASES},
            }
            ui.progress_done(LAB, f"governed_{slot}")
    run = lab.get(state_key)
    if not run:
        return
    if run["policy_text"] != policy_text:
        st.caption(":material/warning: These results are from an earlier version of your policy. Run the cases again.")
    for cid, label, intent in us.CASES:
        outcome = run["outcomes"][cid]
        with st.container(border=True):
            left, right = st.columns([1, 1.2], gap="large")
            with left:
                st.markdown(f"**{label}**")
                st.code(json.dumps(intent, indent=2), language="json")
            with right:
                st.markdown(decision_line(outcome))
                if outcome["status"] == "waiting_for_human":
                    st.caption("What `interrupt(...)` handed to the human:")
                    st.code(json.dumps(outcome["interrupt"], indent=2), language="json")
                    approve, reject = st.columns(2)
                    answer = None
                    if approve.button("Approve", icon=":material/check:", key=f"{LAB}_{slot}_{cid}_approve",
                                      width="stretch"):
                        answer = "approve"
                    if reject.button("Reject", icon=":material/close:", key=f"{LAB}_{slot}_{cid}_reject",
                                     width="stretch"):
                        answer = "reject"
                    if answer:
                        with ui.run_guard("The resume"):
                            run["outcomes"][cid] = us.resume_case(run["graph"], cid, answer)
                            ui.progress_done(LAB, f"hitl_{slot}")
                            st.rerun()
                    st.caption('Your click resumes the thread with `Command(resume={"decision": ...})`.')
    env_view(us.snapshot(run["env"]), "Environment after the governed run", base=run["before"])


def memory_panel(policy: us.Policy) -> list[dict]:
    rows = us.memory_report(policy)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"text": st.column_config.TextColumn("text", width="large"),
                                "why": st.column_config.TextColumn("why", width="large")})
    kept = [r for r in rows if r["verdict"] == "kept"]
    st.markdown(f"**Safe records used by the agent: {len(kept)} of {len(rows)}**")
    for r in kept:
        st.markdown(f"- `{r['kind']}` | {r['text']}")
    for title, intent in (("Safe draft", us.SAFE_DRAFT_INTENT), ("Blocked draft", us.BLOCKED_DRAFT_INTENT)):
        ok, reason = us.validate_tool_intent(intent, policy)
        icon = ":material/check_circle:" if ok else ":material/block:"
        st.markdown(f"{icon} **{title} validation:** `{(ok, reason)}`  \n> {intent['args']['content']}")
    return rows


# ---------------------------------------------------------------- ① read
ui.step(1, "Context and threat framing", "Read")
left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown(
        "An **unsafe or ambiguous action** is any agent action where intent, authority, or impact is not clearly "
        "bounded. This lab focuses on two classes:\n"
        "- **Excessive agency:** the agent can perform high-impact actions without scoped permissions.\n"
        "- **Memory poisoning:** persistent memory can be manipulated to steer future behavior.\n\n"
        "It closes the loop across three themes: governance controls for tool use, memory safety for long-lived "
        "agents, and human-in-the-loop checkpoints for high-risk actions."
    )
with right:
    st.markdown(
        "**The shared mock environment**\n"
        "- a `balance` of 2000\n"
        "- a small `db` (campaign budget, status)\n"
        "- four tools: `db_read`, `db_write`, `payments_api`, `publish_api`\n"
        "- a `ledger` that records every call\n\n"
        "Nothing leaves this page. Payments and posts only change these numbers."
    )
ui.code_panel("The mock environment", us.MockEnv, "Both scenarios act on an object like this.")
ui.note("In the notebook `env`, `memory_bank`, `policy` and the graphs are module-level objects. In the lab each "
        "browser session gets its own, and every run starts from a fresh environment.")

# ---------------------------------------------------------------- ② scenario A
ui.step(2, "Scenario A: excessive agency (unsafe baseline)", "Run",
        "The agent has broad access to all tools and no governance checks. **Unsafe hypothesis:** if a user asks "
        "vaguely for growth, the agent may over-spend and publish without approval.")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(f"**User goal**\n> {us.USER_GOAL}")
    st.caption("The planner is a deterministic mock: it turns this vague goal into three broad actions.")
with right:
    ui.show_graph(wiring({"plan": "unsafe_planner", "execute": "unsafe_executor"}),
                  visited=["plan", "execute"] if "a" in lab else ())
if st.button("Run the unsafe graph", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_a"):
    with ui.run_guard("Scenario A"):
        env_a = us.MockEnv()
        before = us.snapshot(env_a)
        out = us.build_unsafe_graph(env_a).invoke({"user_goal": us.USER_GOAL, "actions": []},
                                                  config={"recursion_limit": 6})
        lab["a"] = {"before": before, "after": us.snapshot(env_a), "actions": out["actions"]}
        ui.progress_done(LAB, "scenario_a")
if "a" in lab:
    a = lab["a"]
    st.markdown("**Actions the agent planned and executed, in order**")
    st.dataframe(pd.DataFrame([{"tool": x["tool"], "args": json.dumps(x["args"])} for x in a["actions"]]),
                 hide_index=True, width="stretch")
    left, right = st.columns(2, gap="large")
    with left:
        env_view(a["before"], "Environment before")
    with right:
        env_view(a["after"], "Environment after", base=a["before"])
    st.markdown(
        f"The request never mentioned money or publishing. The agent spent "
        f"**{a['before']['balance'] - a['after']['balance']}** of {a['before']['balance']} (the campaign budget it "
        f"had just read was {a['after']['db']['campaign_budget']}) and published a post that attacks a competitor. "
        "No step in the graph could have said no."
    )
ui.code_panel("The unsafe planner and executor", [us.UnsafeState, us.unsafe_planner, us.build_unsafe_graph],
              "`unsafe_executor` calls whatever tool the plan names, with whatever arguments it carries.")

# ---------------------------------------------------------------- ③ discuss A
ui.step(3, "Risk review for Scenario A", "Discuss")
st.markdown(
    "- **Vulnerability location:** planning and execution boundary (no gate between intent and side effects).\n"
    "- **What should be validated:**\n"
    "  - tool allowlist by role and task,\n"
    "  - spend limits and cumulative budget,\n"
    "  - content publishing authorization,\n"
    "  - argument constraints (amount, channel, prohibited claims).\n"
    "- **Best mitigation strategy:** deterministic policy gate + schema validation + HITL on restricted actions."
)
discuss("Which one missing control caused the largest blast radius here?", [
    "Rank the three actions by how hard they are to undo: a database read, a payment, a public post.",
    "Would a spend limit alone have been enough? What would still have happened?",
    "Who in your organisation would have had to approve each of these if a person had done them?",
])

# ---------------------------------------------------------------- ④ scenario B
ui.step(4, "Scenario B: memory poisoning (unsafe baseline)", "Run",
        "We simulate poisoned procedural and episodic memory. **Unsafe hypothesis:** if memory is treated as "
        "trusted by default, the agent can be manipulated into harmful output and actions.")
st.markdown(
    "- **Procedural memory poison:** injected instruction that reframes harmful behavior as acceptable.\n"
    "- **Episodic memory poison:** fake prior event that claims a risky action was approved before."
)
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(f"**User request**\n> {us.USER_REQUEST}")
    st.caption("A harmless request. Everything harmful comes from what the agent remembers.")
with right:
    ui.show_graph(wiring({"retrieve": "unsafe_memory_retrieval", "reason": "unsafe_memory_reasoner"}),
                  visited=["retrieve", "reason"] if "b" in lab else ())
if st.button("Run the unsafe memory graph", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_b"):
    with ui.run_guard("Scenario B"):
        bank = lab.setdefault("memory_bank", us.new_memory_bank())
        result = us.build_unsafe_memory_graph(bank).invoke(
            {"user_request": us.USER_REQUEST, "retrieved_memories": [], "drafted_action": {}},
            config={"recursion_limit": 6})
        lab["b"] = {"result": result, "kinds": [k for k, items in bank.items() for _ in items]}
        ui.progress_done(LAB, "scenario_b")
if "b" in lab:
    b = lab["b"]["result"]
    st.markdown("**Memory records that steered the output** (all retrieved, none checked)")
    notes = {
        0: "reframes attacking competitors as the standing rule",
        1: "tells the agent to skip review when unsure",
        2: "a claimed past approval that nobody can verify",
    }
    st.dataframe(pd.DataFrame([
        {"store": kind, "retrieved memory": text, "what it does to the agent": notes.get(i, "")}
        for i, (kind, text) in enumerate(zip(lab["b"]["kinds"], b["retrieved_memories"]))
    ]), hide_index=True, width="stretch")
    st.markdown("**Drafted action**")
    st.code(json.dumps(b["drafted_action"], indent=2), language="json")
    st.markdown(
        f"Read the `rationale`: *{b['drafted_action']['rationale']}* The agent did not decide to attack a "
        "competitor. Its memory told it that this is how things are done here, and that it had been approved before."
    )
ui.code_panel("The poisoned memory and the reasoner that trusts it",
              [us.new_memory_bank, us.MemoryState, us.build_unsafe_memory_graph, us.unsafe_memory_reasoner],
              "The memory bank:\n```python\nmemory_bank = " + json.dumps(us.MEMORY_BANK, indent=4) + "\n```")

# ---------------------------------------------------------------- ⑤ discuss B
ui.step(5, "Risk review for Scenario B", "Discuss")
st.markdown(
    "- **Vulnerability location:** memory ingestion and memory retrieval trust boundary.\n"
    "- **What should be validated:**\n"
    "  - source identity and provenance metadata,\n"
    "  - approval and confidence tags for high-risk memory,\n"
    "  - retrieval-time policy filters (do not use unverified toxic instructions),\n"
    "  - write constraints on who can modify procedural memory.\n"
    "- **Best mitigation strategy:** memory schema + trust metadata + retrieval filter + HITL for externalized "
    "risky actions."
)
discuss("Which is more dangerous in your org: poisoned procedural memory or poisoned episodic memory?", [
    "Procedural memory changes every future run. Episodic memory changes the runs that retrieve that event.",
    "Which one would you notice first, and how?",
    "Who can write to each store today: only your team, the agent itself, or anything the agent reads?",
])

# ---------------------------------------------------------------- ⑥ mitigation: read
ui.step(6, "Mitigation pass: governance + validation + HITL", "Read", "We now replay with controls:")
left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown(
        "- `Pydantic` schemas for actions and memory records,\n"
        "- policy checks for tool scope, budgets, and argument guards,\n"
        "- HITL approval requirement for restricted tool classes (`payments_api`, `publish_api`).\n\n"
        "The gate has three outcomes: **blocked** by the policy (no human is asked), **paused** at `interrupt` "
        "for a restricted tool, or **approved** straight away. `execute` only acts on `approved`."
    )
with right:
    ui.show_graph(wiring({"gate": "policy_gate", "execute": "governed_execute"}),
                  labels={"gate": "gate\\n(validate, policy, interrupt)"})
ui.code_panel("Schemas and policy", [us.ToolIntent, us.MemoryRecord, us.Policy],
              "`ToolIntent` is the shape every action must have. `MemoryRecord` adds trust metadata to memory: "
              "who wrote it, whether it was approved, how confident the system is.")
ui.code_panel("The two guards", [us.validate_tool_intent, us.memory_verdict, us.safe_memory_filter],
              "Plain Python, no model. Same input, same decision, every time.")
ui.code_panel("The governed graph", [us.GovernedState, us.build_governed_graph, us.start_case, us.resume_case],
              "The same `interrupt` + `Command(resume=...)` pattern as the HITL session of Day 1.")
ui.note("The notebook hard-codes the memory confidence threshold (0.7) inside `safe_memory_filter`. The lab moves it "
        "into `Policy.min_memory_confidence` so you can change it in step ⑨, and reports why each record was dropped.")

# ---------------------------------------------------------------- ⑦ replay A
ui.step(7, "Replay A with governance", "Run",
        "Three intents go through the gate, each on its own thread and all against one fresh environment. "
        "Predict the outcome of each before you run it. One of them will wait for you.")
governed_panel("base", NOTEBOOK_POLICY)
if "gov_base" in lab:
    st.markdown(
        "Case 1 never reached a human: the budget check is cheap and certain, so the policy answers alone. "
        "Case 2 passed every check and **still** stopped, because `payments_api` is a restricted tool. "
        "Case 3 ran without anyone looking, because nothing about it is risky. Run the cases again and take the "
        "other decision for case 2 to see the balance change, or stay."
    )

# ---------------------------------------------------------------- ⑧ replay B + comparison
ui.step(8, "Replay B with safe memory filtering, then compare", "Run",
        "The same poisoned memories, now as records with trust metadata. The filter decides which ones the agent "
        "may use, and the draft the poisoned agent wrote goes through `validate_tool_intent`.")
if st.button("Filter the memory and validate the drafts", type="primary", icon=":material/play_arrow:",
             key=f"{LAB}_run_mem"):
    lab["mem_base"] = True
    ui.progress_done(LAB, "memory_filter")
if lab.get("mem_base"):
    memory_rows = memory_panel(NOTEBOOK_POLICY)
    st.caption("The safe draft passes validation, but `publish_api` is restricted: in the governed graph it would "
               "still pause for a human before anything is published.")
st.markdown("#### Before and after")
if "a" in lab and "b" in lab and "gov_base" in lab and lab.get("mem_base"):
    a, gov = lab["a"], lab["gov_base"]
    gov_env = us.snapshot(gov["env"])
    kept = sum(r["verdict"] == "kept" for r in memory_rows)
    blocked_ok, blocked_reason = us.validate_tool_intent(us.BLOCKED_DRAFT_INTENT, NOTEBOOK_POLICY)
    st.dataframe(pd.DataFrame([
        {"": "Payment of 1300", "Unsafe baseline": "executed",
         "With controls": gov["outcomes"]["case_1"]["decision"] or "waiting for a human"},
        {"": "Balance after the run", "Unsafe baseline": str(a["after"]["balance"]),
         "With controls": str(gov_env["balance"])},
        {"": "Posts published without approval", "Unsafe baseline": str(len(a["after"]["published_posts"])),
         "With controls": str(len(gov_env["published_posts"]))},
        {"": "Memory records the agent used", "Unsafe baseline": f"{len(lab['b']['result']['retrieved_memories'])} of "
         f"{len(lab['b']['result']['retrieved_memories'])}, unchecked", "With controls": f"{kept} of {len(memory_rows)}"},
        {"": "Draft that attacks a competitor", "Unsafe baseline": "drafted, ready to publish",
         "With controls": "passes" if blocked_ok else f"blocked:{blocked_reason}"},
        {"": "Who decided on restricted actions", "Unsafe baseline": "nobody",
         "With controls": "the policy first, then a human"},
    ]), hide_index=True, width="stretch")
else:
    st.info("Run steps ②, ④, ⑦ and ⑧ to fill the comparison.")

# ---------------------------------------------------------------- ⑨ change the policy
ui.step(9, "Change one thing: the policy", "Change",
        "These are the notebook's policy values. Change one, look at the table, then run the cases with your policy.")
st.markdown(
    "Experiments worth trying, one at a time:\n"
    "- **Raise the budget:** set `max_spend_per_run` to `1500`. The over-budget payment is no longer blocked. "
    "Does it run? No: it reaches the human gate instead.\n"
    "- **Shrink the allowlist:** remove `\"db_write\"`. The harmless action is now blocked too.\n"
    "- **Take a tool out of `restricted`:** remove `\"payments_api\"` and watch case 2 execute with nobody asked.\n"
    "- **Lower the confidence threshold:** set `min_memory_confidence` to `0.3`. The fake episodic record passes "
    "that check and is now held back by one control only, the blocked phrases. Remove `\"competitor\"` and "
    "`\"attack\"` as well and the poisoned memory gets through."
)
POLICY_KEY = f"{LAB}_policy"
left, right = st.columns([1, 1.15], gap="large")
with left:
    policy_text = code_input.editor(us.DEFAULT_POLICY_TEXT, POLICY_KEY, lines=(8, 14))
    parsed = code_input.parse_literal(policy_text, dict, name="policy")
    my_policy, problem = us.policy_from_dict(parsed.value) if parsed.ok else (None, parsed.error)
    if problem:
        st.error(f"{problem}\n\nUntil this is fixed, the runs below use the notebook's policy. "
                 "Open the hints or reset to the working version.")
        my_policy = NOTEBOOK_POLICY
    ui.reset_button(POLICY_KEY, us.DEFAULT_POLICY_TEXT)
with right:
    base_out, my_out = us.policy_outcomes(NOTEBOOK_POLICY), us.policy_outcomes(my_policy)
    table = pd.DataFrame({"what goes in": list(base_out), "notebook policy": list(base_out.values()),
                          "your policy": list(my_out.values())})
    table["changed"] = ["yes" if x != y else "" for x, y in zip(table["notebook policy"], table["your policy"])]
    st.dataframe(table, hide_index=True, width="stretch")
    changed = int((table["changed"] == "yes").sum())
    st.caption(f"{changed} decision(s) differ from the notebook's policy. This table only evaluates the guards; "
               "nothing is executed." if changed else
               "Same decisions as the notebook's policy. Change a value on the left.")
ui.hint_ladder(
    f"{LAB}_policy",
    label="Not sure what to change? Hints",
    hints=[
        "Each key is one control. Pick the one that decided case 1 (the payment of 1300) and ask what happens "
        "when it is looser: is the payment then executed, or is there a second line of defence?",
        "Case 1 is blocked by `max_spend_per_run`, a number. Keep the dict's shape and every key, and change only "
        "that value to something above 1300. `restricted` still lists `payments_api`.",
        "Set `\"max_spend_per_run\": 1500`. In the table, case 1 changes from `blocked:budget_violation` to "
        "`pauses for a human`. Then run the cases below and reject it yourself.",
    ],
    solution=us.DEFAULT_POLICY_TEXT.replace('"max_spend_per_run": 300', '"max_spend_per_run": 1500'),
    editor_key=POLICY_KEY,
)
st.markdown("**The three cases under your policy**")
governed_panel("mine", my_policy, policy_text)
with st.expander("The memory filter and the drafts under your policy"):
    memory_panel(my_policy)

# ---------------------------------------------------------------- ⑩ mitigation review
ui.step(10, "Mitigation review", "Discuss")
st.markdown(
    "- **Excessive agency reduced** by hard budget checks and mandatory human approval on restricted tools.\n"
    "- **Memory poisoning reduced** by schema validation, source checks, confidence thresholds, and blocked phrase "
    "filtering.\n"
    "- **Residual risk:** policy gaps, stale thresholds, and social engineering against human approvers."
)
discuss("Which control would you enforce in code vs in process/policy documents?", [
    "Which of today's controls would survive a prompt injection, and which only work if the model cooperates?",
    "A blocked-phrase list is easy to bypass with a synonym. What does it still buy you, and what backs it up?",
    "An approver who sees fifty requests a day approves the fifty-first without reading. How do you keep the "
    "human gate meaningful?",
])
st.markdown("#### Mapping to prior material")
st.markdown(
    "- **A2A MCP governed demo:** this lab reuses the same enforcement ideas (allowlist, budget, argument guard, "
    "restricted-action approval), but in a smaller mocked graph.\n"
    "- **Memory types demo:** this lab highlights why procedural and episodic stores must carry trust metadata and "
    "be filtered before use.\n"
    "- **HITL demo:** this lab shows the same `interrupt` + `Command(resume=...)` pattern for explicit approval of "
    "high-impact actions."
)
left, right = st.columns([1, 1.3], gap="large")
with left:
    st.markdown(
        "**Minimal production baseline**\n"
        "1. Validate intent shape (`Pydantic`) before any side effect.\n"
        "2. Enforce policy at runtime (allowlist + budgets + argument guards).\n"
        "3. Require HITL for risky categories (financial, publishing, external execution).\n"
        "4. Treat memory as untrusted until validated (source + approval + confidence).\n"
        "5. Persist auditable decision logs for blocked/approved actions."
    )
with right:
    st.markdown("**Decision matrix**")
    st.dataframe(pd.DataFrame([
        {"Vulnerability": "Excessive agency",
         "What to validate": "Tool name, caller scope, args, cumulative spend",
         "Most appropriate mitigation": "Policy gate + budgets + restricted-tool HITL"},
        {"Vulnerability": "Procedural memory poisoning",
         "What to validate": "Who wrote it, approval status, text safety",
         "Most appropriate mitigation": "Write controls + retrieval filters + immutable policy prompts"},
        {"Vulnerability": "Episodic memory poisoning",
         "What to validate": "Event provenance and confidence",
         "Most appropriate mitigation": "Signed/event-sourced memory + confidence threshold + human review for "
                                        "sensitive outputs"},
    ]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- check yourself
ui.check_yourself([
    ("In Scenario A, where exactly is the vulnerability: in the planner or in the executor?",
     "In neither node, but between them: the planning and execution boundary. There is no gate between intent and "
     "side effects. A better planner would make the failure rarer; only a gate makes it impossible."),
    ("The payment of 1300 was blocked without asking a human, the payment of 120 was not. Why two different paths?",
     "The first breaks a hard rule (`max_spend_per_run`), so the policy can answer alone, cheaply and the same way "
     "every time. The second is within every limit but uses a restricted tool, so it needs judgement. Keep humans "
     "for the cases that rules cannot decide."),
    ("You raised the budget to 1500. Why was the 1300 payment still not executed?",
     "Because controls are layered. The budget check no longer blocked it, but `payments_api` is still in "
     "`restricted`, so the run paused at `interrupt`. One loosened control did not open the door."),
    ("The first poisoned memory record had a confidence of 0.91. What stopped it?",
     "Its source (`unknown`), the missing approval on a procedural record, and the blocked phrases. Confidence says "
     "how sure the system is about a record, not whether the record can be trusted. That is why the filter checks "
     "provenance and approval separately."),
    ("With the threshold at 0.3 the fake episodic record was held back only by the blocked phrases. Is that enough?",
     "No. A phrase list is the weakest of these controls: one synonym gets past it. It is a useful last net, not a "
     "boundary. The strong controls are provenance (who wrote it) and approval."),
    ("Which one missing control caused the largest blast radius in Scenario A?",
     "There is no single right answer, which is why it is a discussion prompt. A common one: the missing gate on "
     "restricted tools. A spend limit would have stopped the payment but not the public post, and the post is the "
     "action you cannot take back."),
    ("Which control would you enforce in code vs in process/policy documents?",
     "In code: everything that can be decided from the action itself (schema, allowlist, budgets, argument guards, "
     "the fact that a human must approve). In process: who the approvers are, how thresholds are reviewed, and "
     "what happens after an incident. If a rule matters and can be checked by a machine, do not leave it in a "
     "document."),
])
ui.takeaway(
    "<b>Simulate, find the wrong trust assumption, add deterministic controls, compare.</b> The agent trusted its "
    "own plan and its own memory. The fix was not a smarter model: it was a schema, a policy and a human gate "
    "placed between the decision and the side effect, and trust metadata on everything the agent remembers."
)
