import json

import streamlit as st

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import json_trap as jt

LAB = "d2s1b_json_trap"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

ui.page_header(
    day=2, session=1,
    title="The JSON trap and validated handoffs",
    subtitle=(
        "Two messy stakeholder inputs become **two different contracts**: an agent workflow spec and a coding "
        "scaffold. The critical idea: **structured output from an LLM is still untrusted bytes until you validate "
        "it again at the handoff boundary.** `json.loads` succeeds, the keys look right, and you still do not have "
        "a contract-safe object. That is the JSON trap."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_SESSION_1_structured_spec_langgraph.ipynb",
)
sm.where_this_fits(
    "d2s1",
    responsible="every handoff between steps: the data is checked against the contract before the next node uses it.",
    builds_on="the contract idea from Lab 1a and the explicit graph from Day 1. Validation becomes a node and an edge.",
    breaks_without="trusts anything that parses as JSON, so one bad field from a UI, a merge or another service "
                   "reaches tickets, graphs and codegen unnoticed.",
)
ui.task_card(
    task="Take a free-form task description and define a minimal schema, configuration, and prompt so that an agent "
         "can consistently turn it into structured data for a downstream tool or coding workflow",
    todos=[
        "**① Read `WorkflowSpec`:** nested models and invariants for an agent-shaped contract.",
        "**② Read `CodingScaffold`:** ordered steps for a codegen-shaped contract.",
        "**③ The JSON trap:** edit a payload that parses but does not validate, until it does.",
        "**④ Run the extraction** of both contracts from messy text.",
        "**⑤ Run the graph:** classify, extract, **validate the handoff**, then emit or fail.",
        "**⑥ Corrupt the handoff:** change one nested `step_id` on the wire and follow the route.",
        "**⑦ Change the contract:** delete one invariant and watch the bad payload go through.",
        "**⑧ Check yourself.**",
    ],
    why=(
        "- **Nested models** encode roles. A flat JSON blob cannot tell an *escalation* from a *capability*, so the "
        "next node would interpret the same string again.\n"
        "- **Validators and constraints** catch silent garbage (slug rules, duplicate step ids, escalation without "
        "HITL) **before** tickets, graphs or codegen consume the payload.\n"
        "- **Wire format is not the domain model.** Over HTTP, queues or a database row you only have bytes. "
        "Re-validation on receive turns one team's obvious JSON into another team's guaranteed `WorkflowSpec`, or a "
        "hard error.\n"
        "- **Each graph node is a process boundary.** If validation is not in the graph, it is usually implicit "
        "and missing in production."
    ),
    remember="Valid JSON is not a valid object. Trust does not transfer across a boundary: validate against the "
             "contract every time data is handed over.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
MAX_TOKENS = 2500
WIRING = jt.graph_wiring()


def build(contract=jt.WorkflowSpec):
    return jt.build_app(llm.chat_model(max_tokens=MAX_TOKENS), contract)


def run_live(message: str, label: str) -> dict:
    """One graph run with live node-by-node progress."""
    app = build()
    with st.status(label, expanded=True) as status:
        result = jt.run_graph(app, message, on_step=lambda n, node, trace: status.write(f"step {n}: `{node}`  ({trace})"))
        failed = "validation_fail" in result["visited"]
        status.update(label=f"Done in {len(result['visited'])} nodes" + (", ended in validation_fail" if failed else ""),
                      state="error" if failed else "complete", expanded=False)
    return result


def show_run(result: dict, show_wire: bool = True) -> None:
    state = result["state"]
    st.markdown("**trace:** " + " → ".join(f"`{t}`" for t in state.get("trace", [])))
    ui.show_graph(WIRING, visited=result["visited"])
    if "validation_fail" in result["visited"]:
        st.error("The handoff was rejected. The route went to `validation_fail`, and no emit node ran.")
    with st.container(border=True):
        st.markdown(state.get("artifact", "")[:4000])
    if show_wire and state.get("draft_json"):
        with st.expander("`draft_json`: the string that crossed the boundary"):
            try:
                st.code(json.dumps(json.loads(state["draft_json"]), indent=2, ensure_ascii=False)[:5000], language="json")
            except ValueError:
                st.code(state["draft_json"][:5000], language="json")


def show_error(text: str) -> None:
    st.code(text[:2500], language="text")


# ---------------------------------------------------------------- ① WorkflowSpec
ui.step(1, "`WorkflowSpec`: an agent-shaped contract (nested models + invariants)", "Read",
        "The smallest useful contract for describing an internal assistant: what it may do, what it must refuse, "
        "when to escalate, which tools it needs, and whether humans belong in the loop.")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "Product and policy people write prose. Your **router, tool registry and HITL subgraph** need *fields*. "
        "If those fields are vague, every downstream step re-LLMs the same paragraph and you have no single source "
        "of truth."
    )
    st.markdown(
        "- **`EscalationTrigger`:** one record per *when this happens, route to X*. Forces `target_team` and "
        "`severity` instead of a free-text blob.\n"
        "- **`ToolNeed`:** integrations are not just names. Each has a **purpose**.\n"
        "- **`@field_validator` on the tool `name`:** enforces slug-safe identifiers (`vector_db`, not "
        "`\"Vector DB \"`), so labels, env vars and metric tags stay stable."
    )
with right:
    st.markdown(
        "- **`@model_validator` (escalations require HITL):** a **business invariant**. You cannot claim automated "
        "escalation to legal without admitting humans in the loop. It catches inconsistent specs before the graph "
        "is built.\n"
        "- **`computed_field` `escalation_count`:** derived data on the model, and in `model_dump`, without "
        "duplicating source fields.\n"
        "- **`ConfigDict(str_strip_whitespace=True, validate_assignment=True)`:** trims sloppy strings and "
        "re-validates when you mutate attributes."
    )
ui.code_panel("The nested models", [jt.EscalationTrigger, jt.ToolNeed],
              "`_SLUG = re.compile(r'^[a-z][a-z0-9_]{1,63}$')`", expanded=False)
ui.code_panel("`WorkflowSpec`", jt.WorkflowSpec,
              "Three validators and one computed field. Find the one rule that looks at two fields at once.",
              expanded=True)

# ---------------------------------------------------------------- ② CodingScaffold
ui.step(2, "`CodingScaffold`: a codegen-shaped contract (steps as models)", "Read",
        "Turns *build a small script that…* into an **ordered pipeline**: typed steps, explicit input and output, "
        "optional dependencies and edge cases.")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "Code generators, README templates and review bots need **structure**, not a single block of text. Ordered "
        "`ProcessingStep` items are a minimal executable plan. They map naturally to functions, tickets or test cases."
    )
with right:
    st.markdown(
        "- **`ProcessingStep`:** a stable `step_id` and a readable `description`.\n"
        "- **`@field_validator` on `step_id`:** the same slug discipline as for tools.\n"
        "- **`@model_validator` (unique `step_id`s):** prevents ambiguous pipelines before you generate code.\n"
        "- **`computed_field` `suggested_entrypoint`:** attaches a convention (`main.py::main`) without storing it "
        "in every payload."
    )
ui.code_panel("`ProcessingStep` and `CodingScaffold`", [jt.ProcessingStep, jt.CodingScaffold])

# ---------------------------------------------------------------- ③ the JSON trap
ui.step(3, "The JSON trap: it parses, but is it a `WorkflowSpec`?", "Change",
        "Logs, queues and browser clients give you strings. `json.loads` only guarantees **syntax**. Required "
        "fields, types, nested shape and **policies** live in the contract. This payload loads without complaint. "
        "Read both verdicts, then **edit the JSON until it validates**.")
TRAP_KEY = f"{LAB}_payload"
left, right = st.columns([1, 1.15], gap="large")
with left:
    payload_text = code_input.editor(jt.BAD_JSON, TRAP_KEY, lines=(12, 20), lang="json")[:jt.MAX_JSON_CHARS]
    ui.reset_button(TRAP_KEY, jt.BAD_JSON, label="Reset to the notebook's payload")
trap = jt.check_payload(payload_text)
with right:
    if trap["json_ok"]:
        st.success("`json.loads`: OK. This is valid JSON.")
    else:
        st.error(f"`json.loads`: JSONDecodeError. {trap['json_error']}\n\nFix the syntax first, or reset the payload.")
    if trap["valid"]:
        st.success(f"`WorkflowSpec.model_validate_json`: OK. `escalation_count` = {trap['obj'].escalation_count}, "
                   f"`human_in_loop` = {trap['obj'].human_in_loop}.")
        ui.progress_done(LAB, "trap_fixed")
    elif trap["json_ok"]:
        st.error("`WorkflowSpec.model_validate_json`: ValidationError. Pydantic rejects (model / business rules):")
        show_error(trap["error"])
if trap["json_ok"] and not trap["valid"]:
    st.markdown("Same string, two answers. **Business invariants are not JSON's job.**")
ui.hint_ladder(
    f"{LAB}_trap",
    hints=[
        "Read the last lines of the error. It names the rule that failed, and that rule looks at two fields of the "
        "payload at once.",
        "The rule is `escalations_require_hitl` in step ①: a spec with a non-empty `escalation_triggers` list must "
        "have `human_in_loop` set to true. There are two honest ways to satisfy it.",
        "Either change `\"human_in_loop\": false` to `true`, or make `\"escalation_triggers\"` an empty list `[]`. "
        "The first one keeps the escalation to legal, which is what the stakeholder asked for.",
    ],
    solution=jt.FIXED_JSON,
    solution_lang="json",
    editor_key=TRAP_KEY,
)

st.markdown("**Second half of the trap: the wrong top-level model**")
st.markdown(
    "A payload can be perfectly fine and still be rejected, because it is validated against the wrong contract. "
    "This dict is scaffold-shaped. `WorkflowSpec` cannot validate it. A **`TypeAdapter` over the union** of both "
    "contracts can. Routing and validation are related: you must validate against the **intended** contract."
)
demo = jt.wrong_model_demo(jt.SCAFFOLD_LIKE)
left, right = st.columns([1, 1.15], gap="large")
with left:
    st.code("scaffold_like = " + json.dumps(jt.SCAFFOLD_LIKE, indent=4), language="python")
with right:
    st.error("`WorkflowSpec.model_validate(scaffold_like)`: ValidationError")
    show_error(demo["workflow_error"])
    st.success(f"`TypeAdapter(WorkflowSpec | CodingScaffold).validate_python(scaffold_like)` → "
               f"`{demo['union_type']}`, suggested entrypoint `{demo['entrypoint']}`")
if trap["json_ok"]:
    try:
        own = jt.wrong_model_demo(json.loads(payload_text))
        verdict = (f"→ `{own['union_type']}`" if own["union_type"]
                   else "→ rejected by both contracts (it is workflow-shaped, but breaks the workflow's rule)")
    except Exception as e:  # noqa: BLE001 - e.g. the JSON is a list, not an object
        verdict = f"→ `{type(e).__name__}`"
    st.caption(f"Your payload from the editor through the same union adapter {verdict}.")
ui.code_panel("The two checks behind this step", [jt.check_payload, jt.wrong_model_demo],
              "`WorkflowOrScaffold = TypeAdapter(WorkflowSpec | CodingScaffold)`")

# ---------------------------------------------------------------- ④ extraction
ui.step(4, "Extraction: messy text to both contracts", "Run",
        "`with_structured_output` is called twice, once per contract, each with a small system prompt. This is the "
        "fastest way to iterate on schemas. It is **not** where trust should end.")
left, right = st.columns(2, gap="large")
with left:
    st.markdown(f"**`MESSY_WORKFLOW`**  \n> {jt.MESSY_WORKFLOW}")
with right:
    st.markdown(f"**`MESSY_SCAFFOLD`**  \n> {jt.MESSY_SCAFFOLD}")
ui.code_panel("Prompts and extraction functions", [jt.extract_workflow_spec, jt.extract_coding_scaffold],
              f"```text\n{jt.WORKFLOW_EXTRACT_SYSTEM}```\n```text\n{jt.SCAFFOLD_EXTRACT_SYSTEM}```")
if st.button("Extract both specs", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_extract"):
    with ui.run_guard("The extraction"):
        model = llm.chat_model(max_tokens=MAX_TOKENS)
        with st.status("Extracting…", expanded=True) as status:
            status.write("`WorkflowSpec` from `MESSY_WORKFLOW`: one model call")
            wf = jt.extract_workflow_spec(model, jt.MESSY_WORKFLOW)
            status.write("`CodingScaffold` from `MESSY_SCAFFOLD`: one model call")
            cs = jt.extract_coding_scaffold(model, jt.MESSY_SCAFFOLD)
            status.update(label="Done: 2 model calls", state="complete", expanded=False)
        lab["extract"] = {"wf": wf, "cs": cs}
        ui.progress_done(LAB, "extract")
st.caption("2 model calls.")
if "extract" in lab:
    wf, cs = lab["extract"]["wf"], lab["extract"]["cs"]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**WorkflowSpec OK:** {len(wf.capabilities)} capabilities, `escalation_count` = "
                    f"{wf.escalation_count}, `human_in_loop` = {wf.human_in_loop}")
        st.code(wf.model_dump_json(indent=2), language="json")
    with right:
        st.markdown(f"**CodingScaffold OK:** `{cs.suggested_entrypoint}`, {len(cs.processing_steps)} steps")
        st.code(cs.model_dump_json(indent=2), language="json")
    st.markdown(
        "Both objects passed their validators inside this process. `escalation_count` and `suggested_entrypoint` "
        "were never written by the model: they are computed. Now the question of step ⑤: what does the *next* "
        "node receive?"
    )
ui.note(f"The notebook calls `openai/gpt-5.4-nano`; the lab uses `{llm.MODEL_DEFAULT}`, also through OpenRouter. "
        "The chat model is passed into the functions instead of being a global.")

# ---------------------------------------------------------------- ⑤ the graph
ui.step(5, "The graph: classify → extract → validate handoff → emit", "Run",
        "The real lesson is the middle edge. `draft_json` is treated as **untrusted wire data** and must pass "
        "`model_validate_json` before any emit node runs.")
left, right = st.columns([1, 1.5], gap="large")
with left:
    st.markdown(
        "| Node | Role |\n|---|---|\n"
        "| `classify` | Chooses `workflow` vs `coding` so the right extractor runs. |\n"
        "| `extract_*` | Calls the LLM with structured output, then **drops JSON on the wire** (`draft_json`). |\n"
        "| `validate_*` | **Mandatory** `model_validate_json`. Failure sets `last_error` and routes to `validation_fail`. |\n"
        "| `emit_*` | Turns **already validated** dicts into markdown briefs. Boring string formatting. |\n"
        "| `validation_fail` | Surfaces the `ValidationError`. A stub for retry, dead-letter or a human queue. |"
    )
with right:
    ui.show_graph(WIRING)
    st.caption("Solid arrow: always taken. Dashed arrow: chosen by a router (`workflow` / `coding`, `ok` / `fail`).")
st.markdown(
    "**Why validate twice if `with_structured_output` already gave you a model?** Because the in-memory object in "
    "node A is not what node B receives once you cross a queue, HTTP or another team's deploy. The lab simulates "
    "that boundary by passing `draft_json` **as a string** between nodes. Trust does not transfer just because an "
    "earlier node used a schema-aware extraction method."
)
ui.code_panel("State, routers and the validate / emit nodes",
              [jt.GraphState, jt.route_by_kind, jt.node_validate_workflow, jt.node_validate_scaffold,
               jt.route_after_validate_workflow, jt.route_after_validate_scaffold, jt.node_emit_workflow,
               jt.node_emit_scaffold, jt.node_validation_fail])
ui.code_panel("The nodes that call the model, and the graph", [jt.RequestKind, jt.build_app, jt.run_graph],
              "The wiring `build_app` uses, as in the notebook:\n```python\n" + jt.GRAPH_WIRING + "```")
st.markdown(f"**Workflow message**  \n> {jt.MESSY_WORKFLOW}")
if st.button("Run the workflow message", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_wf"):
    with ui.run_guard("The run"):
        lab["run_workflow"] = run_live(jt.MESSY_WORKFLOW, "Running the workflow message…")
        ui.progress_done(LAB, "graph_workflow")
if "run_workflow" in lab:
    show_run(lab["run_workflow"])
st.markdown(f"**Coding message**  \n> {jt.MESSY_SCAFFOLD}")
if st.button("Run the coding message", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_cs"):
    with ui.run_guard("The run"):
        lab["run_coding"] = run_live(jt.MESSY_SCAFFOLD, "Running the coding message…")
        ui.progress_done(LAB, "graph_coding")
if "run_coding" in lab:
    show_run(lab["run_coding"])
st.caption(f"Each run is 2 model calls (classify, extract) and at most 4 nodes; `recursion_limit={jt.RECURSION_LIMIT}`. "
           "The `trace` list exists only for teaching: it shows the exact path through the nodes.")
if "run_workflow" in lab and "run_coding" in lab:
    st.markdown(
        "Same graph, two paths. `classify` picked the branch, and on each branch the emit node only ran **after** "
        "the validate node said OK. Validation is not a hidden `try` inside the extractor. It is a node with its "
        "own edge to a failure state, so you can see it and test it."
    )

# ---------------------------------------------------------------- ⑥ corrupt the handoff
ui.step(6, "Corrupt the handoff: one bad nested field", "Change",
        "Take the **successful** `draft_json` of the coding run and change one nested value on the wire: the first "
        "`processing_steps[].step_id`. Production bugs rarely delete a whole key. They look like one bad field "
        "from a UI, a spreadsheet import or a helpful formatter.")
CORRUPT_KEY = f"{LAB}_corrupt_value"
ss.setdefault(CORRUPT_KEY, "read@csv")
if lab.pop("apply_corrupt_solution", False):       # set by "Use this" in the hint ladder
    ss[CORRUPT_KEY] = "read@csv"
left, right = st.columns([1, 1.15], gap="large")
with left:
    corrupt_value = st.text_input("New value for `processing_steps[0].step_id`", key=CORRUPT_KEY, max_chars=80)
with right:
    st.code(f'parsed = json.loads(draft_json)\nparsed["processing_steps"][0]["step_id"] = {json.dumps(corrupt_value)}\n'
            "bad_json = json.dumps(parsed)", language="python")
st.markdown(
    "A human-friendly label like `Read CSV` often becomes `read_csv` after **normalization** in the "
    "`field_validator` (spaces to underscores, lowercased), so it may **pass**. `read@csv` still violates the slug "
    "regex after normalization, so the error fires on the **nested** rule. Try both."
)
have_draft = bool(lab.get("run_coding", {}).get("state", {}).get("validated_scaffold"))
if st.button("Corrupt the handoff and validate", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_corrupt"):
    with ui.run_guard("The run"):
        if not have_draft:
            lab["run_coding"] = run_live(jt.MESSY_SCAFFOLD, "No coding run yet: running the coding message first…")
            ui.progress_done(LAB, "graph_coding")
        good = lab["run_coding"]["state"]["draft_json"]
        bad_json, original = jt.corrupt_step_id(good, corrupt_value)
        result = jt.handoff(bad_json, "coding", trace=["manual_inject_corrupt_handoff_nested_step_id"])
        lab["corrupt"] = {**result, "original": original, "value": corrupt_value,
                          "upstream": [n for n in lab["run_coding"]["visited"] if n in ("classify", "extract_scaffold")]}
        ui.progress_done(LAB, "corrupt")
st.caption("No model call if you ran the coding message in step ⑤ (otherwise that run happens first, 2 calls). "
           "The validate and emit nodes are plain Python.")
if "corrupt" in lab:
    run = lab["corrupt"]
    state = run["state"]
    st.markdown(f"`step_id` on the wire: `{run['original']}` → `{run['value']}`")
    st.markdown("**trace:** " + " → ".join(f"`{t}`" for t in state["trace"]))
    ui.show_graph(WIRING, visited=[*run["upstream"], *run["visited"]])
    if "validation_fail" in run["visited"]:
        st.error("**Rejected at the handoff.** Extraction was perfect, the JSON still parses, and the route went "
                 "to `validation_fail` because of one nested value. No artifact was built from the corrupted data.")
        with st.container(border=True):
            st.markdown(state["artifact"][:3000])
    else:
        final_id = state["validated_scaffold"]["processing_steps"][0]["step_id"]
        st.warning(f"**Accepted.** `{run['value']}` was normalized to `{final_id}` and went on to `emit_scaffold`. "
                   "Normalization is a policy choice: some teams prefer to **fail closed** on any non-slug input "
                   "so that bad data never silently becomes canonical.")
        with st.container(border=True):
            st.markdown(state["artifact"][:3000])
ui.hint_ladder(
    f"{LAB}_corrupt",
    label="Which values fail, and why? Hints",
    hints=[
        "The validator `slug_step` (step ②) first normalizes the value: it strips it, lowercases it and turns "
        "spaces and hyphens into underscores. Only then does it test the slug pattern.",
        "The pattern is `^[a-z][a-z0-9_]{1,63}$`: a letter first, then letters, digits or underscores. So "
        "`Read CSV` and `read-csv` pass (both become `read_csv`), while `read@csv`, `1st_step` or a single letter "
        "fail.",
        "There is a second rule on the whole model: `step_id`s must be unique. Copy the id of the second step into "
        "the field and the error comes from `steps_order_unique` instead. To see the notebook's case, use `read@csv`.",
    ],
    solution='parsed["processing_steps"][0]["step_id"] = "read@csv"',
    on_use=lambda: lab.__setitem__("apply_corrupt_solution", True),
)
ui.code_panel("Corrupting the wire and the handoff", [jt.corrupt_step_id, jt.handoff])
ui.note("The notebook calls the validate and emit nodes by hand, so its failed artifact reads `ERROR: …`. The lab "
        "follows the graph's router to `validation_fail`, with the same node functions.")

# ---------------------------------------------------------------- ⑦ change the contract
ui.step(7, "Change the contract: where does the invariant live?", "Change",
        "This is `WorkflowSpec` again. The payload from step ③ (`human_in_loop: false` with an escalation to legal) "
        "is sent through the handoff against **your** version of the contract. **Delete the "
        "`escalations_require_hitl` method** (decorator included) and send the payload again.")
CONTRACT_KEY = f"{LAB}_contract"
left, right = st.columns([1.3, 1], gap="large")
with left:
    contract_text = code_input.editor(jt.EDITABLE_WORKFLOW, CONTRACT_KEY, lines=(14, 30))
contract_parsed = jt.parse_contract(contract_text)
contract = contract_parsed.value["WorkflowSpec"] if contract_parsed.ok else None
with right:
    st.markdown("**The payload on the wire** (the notebook's, unchanged)")
    st.code(jt.BAD_JSON, language="json")
    if contract is not None:
        rule_on = "def escalations_require_hitl" in contract_text
        st.caption("`escalations_require_hitl`: " + ("**on**" if rule_on else "**off** (the method is gone)"))
        live = jt.check_payload(jt.BAD_JSON, contract)
        st.caption("Against your contract this payload is " + ("**valid**." if live["valid"] else "**rejected**."))
ui.editor_feedback(contract_parsed)
st.caption(
    "Nothing you type here is executed. The lab reads the field definitions and builds the model from them. "
    "Methods cannot be defined in the editor: the three validators are registered by name, so keeping a method "
    "attaches the notebook's implementation and deleting it switches that rule off. `EscalationTrigger` and "
    "`ToolNeed` are fixed. The computed field `escalation_count` is left out, because computed fields cannot be "
    "expressed here."
)
col1, col2 = st.columns([1.4, 1])
with col1:
    if st.button("Send the payload through the handoff", type="primary", icon=":material/play_arrow:",
                 disabled=contract is None, key=f"{LAB}_run_contract"):
        with ui.run_guard("The handoff"):
            result = jt.handoff(jt.BAD_JSON, "workflow", contract, trace=["manual_inject_bad_but_valid_json"])
            lab["contract_run"] = {**result, "text": contract_text,
                                   "rule_on": "def escalations_require_hitl" in contract_text}
            ui.progress_done(LAB, "contract")
with col2:
    ui.reset_button(CONTRACT_KEY, jt.EDITABLE_WORKFLOW, label="Reset to the notebook's contract")
st.caption("No model call. The handoff is `validate_workflow` → router → `emit_workflow` or `validation_fail`.")
if "contract_run" in lab:
    run = lab["contract_run"]
    state = run["state"]
    if run["text"] != contract_text:
        st.caption("The result below is from an earlier version of the contract. Send the payload again to update it.")
    st.markdown("**trace:** " + " → ".join(f"`{t}`" for t in state["trace"]))
    ui.show_graph(WIRING, visited=run["visited"])
    if "validation_fail" in run["visited"]:
        if run["rule_on"]:
            st.success("**Stopped at the handoff.** The contract still says that escalations require a human in "
                       "the loop, so the payload never reached `emit_workflow`.")
        else:
            st.info("**Stopped at the handoff, but by a different rule.** `escalations_require_hitl` is off; the "
                    "error below names the field your version of the contract rejects.")
        with st.container(border=True):
            st.markdown(state["artifact"][:3000])
    else:
        st.error("**The bad payload went through.** The JSON did not change. The graph did not change. An agent "
                 "workflow brief now promises an escalation to legal with `HITL: False`, and nothing downstream "
                 "will notice. **The invariant lives in the contract, not in JSON.** Reset the contract to put the "
                 "rule back.")
        with st.container(border=True):
            st.markdown(state["artifact"][:3000])
ui.hint_ladder(
    f"{LAB}_contract",
    hints=[
        "Field types and `Field(...)` limits check one value at a time. The payload passes all of them. Look for "
        "the one rule in the class that compares two fields.",
        "It is the method under `@model_validator(mode=\"after\")`: `escalations_require_hitl`. Delete the "
        "decorator line and the whole method (five lines). Leave the two `@field_validator` methods alone.",
        "After the deletion the class ends with `strip_restricted`. The caption next to the editor should read "
        "*escalations_require_hitl: off* and *this payload is valid*. Then send the payload through the handoff.",
    ],
    solution=jt.EDITABLE_WORKFLOW_NO_INVARIANT,
    editor_key=CONTRACT_KEY,
    label="Not sure what to delete, or editor error? Hints",
)

# ---------------------------------------------------------------- ⑧ check yourself
ui.check_yourself([
    ("The payload in step ③ had every key spelled right and every type correct. Why was it still rejected?",
     "Because of a **cross-field rule**: `escalation_triggers` was non-empty while `human_in_loop` was false. "
     "`json.loads` only checks syntax, and field types only check one value at a time. A business invariant has to "
     "be stated in the contract, here as a `model_validator`."),
    ("`with_structured_output` already returned a validated `WorkflowSpec`. Why does the graph serialize it and "
     "validate it again?",
     "Real systems cross process or service boundaries. The in-memory object in node A is not what node B receives "
     "once there is a queue, HTTP or another team's deploy in between. Only the contract plus validation at each "
     "boundary makes the handoff safe. Trust does not transfer."),
    ("In step ⑥ the extraction was perfect. What failed, and what does that tell you about where bugs come from?",
     "One nested `step_id` was changed after extraction, on the wire. In production the failure is often not that "
     "the LLM hallucinated. It is that something between two services changed the JSON: version skew, a partial "
     "migration, a bad default, a formatter. Validation in the graph makes that failure visible and testable."),
    ("`Read CSV` passed and became `read_csv`. Is that good?",
     "It is a policy choice. Normalizing is friendly and keeps the pipeline moving. Failing closed on any non-slug "
     "input is stricter and guarantees that bad data never silently becomes canonical. Decide per field, and write "
     "the decision into the validator."),
    ("A scaffold-shaped dict was rejected by `WorkflowSpec` and accepted by the union `TypeAdapter`. What is the lesson?",
     "Validation is always *against a contract*, so you must validate against the intended one. Routing and "
     "validation are related: either classify first and pick the model (as the graph does), or validate against a "
     "union of the contracts you accept."),
    ("You deleted one method in step ⑦ and the bad payload produced an artifact. What changed in the JSON, the "
     "prompt or the graph?",
     "Nothing. Only the contract changed. That is why schemas need the same care as code: review, versioning and "
     "tests. A rule that exists only in someone's head, or only in a prompt, is not enforced anywhere."),
    ("What would you put behind `validation_fail` in a real system?",
     "It is a stub here. Typical choices are a repair loop (send the error back to the model with a retry limit), "
     "a dead-letter queue, or a human review queue. What matters is that the failure has a place to go and the "
     "emit node cannot run without a validated object."),
])
ui.takeaway(
    "<b>Validation is a reliability boundary, not formatting.</b> Valid JSON only means the syntax is right. A "
    "contract with nested models and invariants says what the next step may rely on, and it has to be checked "
    "again at every handoff, as its own node with its own failure route."
)
