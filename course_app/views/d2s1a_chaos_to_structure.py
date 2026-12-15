import json

import pandas as pd
import streamlit as st

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import chaos_to_structure as cs

LAB = "d2s1a_chaos_to_structure"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

ui.page_header(
    day=2, session=1,
    title="Stakeholder chaos to structure",
    subtitle=(
        "A stakeholder pings your team with a vague message. Your job is not to be smart about it. Your job is to "
        "**commit to a contract**: which fields exist, what they mean, and what the next tool is allowed to assume. "
        "Here you run a small schema, a config and a prompt on three messy requests, then change each of them and "
        "watch what the downstream artifacts gain or lose."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_SESSION_1_stakeholder_chaos_to_structure.ipynb",
)
sm.where_this_fits(
    "d2s1",
    responsible="the boundary between messy input and the agent: a typed contract that says which fact plays which role.",
    builds_on="the agent loop from Day 1. State, tools and routers all need data they can rely on.",
    breaks_without="passes paragraphs from step to step, and every step interprets the same text again in its own way.",
)
ui.task_card(
    task="Take a free-form task description and define a minimal schema, configuration, and prompt so that an agent "
         "can consistently turn it into structured data for a downstream tool or coding workflow",
    todos=[
        "**① Read the contract:** why `details: list[str]` is not enough, and the reference `TaskSpec`.",
        "**② Run the extraction** on requests A, B and C with the reference schema, config and prompt.",
        "**③ Look downstream:** one spec, four artifacts (GitHub issue, Jira fields, YAML sketch, workflow brief).",
        "**④ Change the config:** flip a `CONFIG` flag, rerun, compare.",
        "**⑤ Change the schema:** strip it down and watch the artifacts lose their structure.",
        "**⑥ Stretch:** add vocabulary hints per `task_type`.",
        "**⑦ Try your own messy request,** or one that fits none of the three types.",
        "**⑧ Check yourself.**",
    ],
    why=(
        "A schema is not just a container. It expresses **what downstream systems are allowed to assume**.\n"
        "- **Downstream tools need roles for each fact.** Jira wants labels and acceptance criteria, codegen wants "
        "inputs, outputs and steps, workflow builders need escalations and tool boundaries.\n"
        "- **Weak fields keep everything an interpretation.** The next hop must re-read free text, so you have not "
        "reduced ambiguity or enabled safe automation.\n"
        "- **Policy lives in config, not only in the prompt.** `CONFIG` decides whether the model may infer or must "
        "abstain into `open_questions`.\n"
        "- Good prompts discipline the model. **Good schemas discipline the system.**"
    ),
    remember="A schema is a contract: it states what the next step may assume. If a fact has no field, the next "
             "step has to guess it again.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
MAX_TOKENS = 2000


def chat():
    return llm.chat_model(max_tokens=MAX_TOKENS)


def dump(spec) -> str:
    return spec.model_dump_json(indent=2)


def show_spec(spec, issues: list[str]) -> None:
    st.code(dump(spec), language="json")
    if issues:
        st.warning("validation notes: " + " ".join(issues))
    else:
        st.caption("validation notes: none")


def _preview(kind: str, spec) -> None:
    try:
        if kind == "github":
            with st.container(border=True):
                st.markdown(cs.task_spec_to_github_issue(spec))
        elif kind == "jira":
            st.code(json.dumps(cs.task_spec_to_jira_simple(spec), indent=2, ensure_ascii=False), language="json")
        elif kind == "yaml":
            st.code(cs.task_spec_to_yaml_sketch(spec), language="yaml")
        else:
            with st.container(border=True):
                st.markdown(cs.task_spec_to_agent_workflow_brief(spec))
    except Exception as e:  # noqa: BLE001 - an unusual field type must not break the page
        st.error(f"This formatter could not read the spec: `{type(e).__name__}: {str(e)[:200]}`")


def show_previews(spec, other=None, titles: tuple[str, str] = ("", "")) -> None:
    """Four downstream artifacts for one spec. With `other`, the two specs are shown side by side."""
    tabs = st.tabs(["GitHub issue", "Jira (flat teaching JSON)", "YAML sketch", "Agent workflow brief"])
    for tab, kind in zip(tabs, ["github", "jira", "yaml", "brief"]):
        with tab:
            if other is None:
                _preview(kind, spec)
            else:
                left, right = st.columns(2, gap="large")
                with left:
                    st.markdown(f"**{titles[0]}**")
                    _preview(kind, spec)
                with right:
                    st.markdown(f"**{titles[1]}**")
                    _preview(kind, other)


def counts(spec) -> str:
    parts = []
    for name in ("must_have", "nice_to_have", "exclusions", "constraints", "open_questions"):
        if cs.has(spec, name):
            parts.append(f"{name}: {len(getattr(spec, name) or [])}")
    return " · ".join(parts) or "no list fields from the reference schema"


def side_by_side(left_title: str, left: dict, right_title: str, right: dict) -> None:
    col_a, col_b = st.columns(2, gap="large")
    for col, title, run in ((col_a, left_title, left), (col_b, right_title, right)):
        with col:
            st.markdown(f"**{title}**")
            st.caption(counts(run["spec"]))
            show_spec(run["spec"], run["issues"])


def run_one(schema, text: str, config: dict, label: str, **kwargs) -> dict:
    """One extraction with live status. Returns {"spec", "issues"}."""
    with st.status(label, expanded=False) as status:
        spec = cs.extract_task_spec(chat(), schema, text, config, **kwargs)
        status.update(label=f"{label} done", state="complete")
    return {"spec": spec, "issues": cs.validate_task_spec(spec, config)}


def baseline_for(label: str) -> dict:
    """The reference run for a request: from step ② if you ran it, otherwise one extra model call."""
    base = lab.get("base", {}).get(label)
    if base is None:
        base = run_one(cs.TaskSpec, cs.REQUESTS[label], cs.DEFAULT_CONFIG, f"Reference run for request {label}")
        lab.setdefault("base_extra", {})[label] = base
    return base


def request_picker(key: str, default: str = "A") -> str:
    labels = list(cs.REQUESTS)
    return st.radio("Request", labels, index=labels.index(default), horizontal=True, key=key,
                    format_func=lambda k: f"{k} ({cs.EXPECTED_TYPE[k]})")


# ---------------------------------------------------------------- ① read
ui.step(1, "The contract: why `details: list[str]` is not enough", "Read")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown("**A deliberately weak schema**")
    st.code("class BadSpec(BaseModel):\n    request: str\n    details: list[str]", language="python")
    st.markdown(
        "1. **Downstream tools need roles for each fact.** Jira wants components, labels, acceptance criteria. "
        "Codegen wants inputs, outputs and steps. Workflow builders need triggers, escalations and tool boundaries. "
        "`details: list[str]` does not tell you which string is a constraint, a feature or an open question.\n"
        "2. **Everything is still interpretation.** The next hop must re-read unstructured text inside `details`, "
        "so you have not reduced ambiguity or enabled safe automation.\n"
        "3. **Minimal upgrade path:** add a discriminant (`task_type`), separate **must** vs **nice-to-have** vs "
        "**exclusions**, record **output format** and **human handoff**, and reserve **open_questions** for "
        "explicit abstention instead of silent guessing."
    )
with right:
    st.markdown("**The reference `TaskSpec`: each field feeds something downstream**")
    st.dataframe(pd.DataFrame(
        [{"Field": name, "Type": str(info.annotation).replace("typing.", "").replace("<class '", "").replace("'>", ""),
          "Downstream use": cs.DOWNSTREAM_USE[name]} for name, info in cs.TaskSpec.model_fields.items()]
    ), hide_index=True, width="stretch")
    st.caption("List values use snake_case tokens so labels stay stable across exports "
               "(Jira labels, YAML keys, codegen identifiers).")
ui.code_panel("The reference schema", [cs._snake_token, cs.TaskSpec],
              "Compared with a starter schema it adds `priority` (ticketing tools assume it), `nice_to_have` "
              "(kept apart from `exclusions`) and `constraints` (non-functional requirements).")
ui.code_panel("Configuration + validation", [cs.validate_task_spec],
              "`CONFIG` is the single place to flip **policy**: "
              f"`CONFIG = {cs.DEFAULT_CONFIG}`. The check runs in Python after the extraction.")
ui.code_panel("The system prompt, aligned with `CONFIG`", [cs.slot_lines, cs.build_system_prompt],
              "The prompt names each schema field so the model maps language to **slots**, not to a generic paragraph.")
ui.code_panel("Extraction", cs.extract_task_spec, "One call: `with_structured_output(schema)`.")
ui.code_panel("Downstream formatters",
              [cs.task_spec_to_github_issue, cs.task_spec_to_jira_simple, cs.task_spec_to_jira_fields,
               cs.task_spec_to_yaml_sketch, cs.task_spec_to_agent_workflow_brief],
              "Each function is **boring**: string formatting only, no second LLM pass.")
with st.expander(":material/description: The system prompt the reference setup sends"):
    st.code(cs.build_system_prompt(cs.TaskSpec, cs.DEFAULT_CONFIG), language="text")
ui.note(f"The notebook calls `openai/gpt-oss-120b`; the lab uses `{llm.MODEL_DEFAULT}`, also through OpenRouter. "
        "In the lab `CONFIG` and the schema are passed in as arguments, and the prompt and formatters only use fields "
        "the schema really has, so that you can edit the schema in step ⑤.")

# ---------------------------------------------------------------- ② baseline
ui.step(2, "Run the extraction on requests A, B and C", "Run",
        "Three messy requests, one schema. Before you run it, predict the `task_type` of each and which request "
        "sets `human_handoff`.")
for label, text in cs.REQUESTS.items():
    st.markdown(f"**Request {label}**  \n> {text}")
if st.button("Run the extraction on A, B and C", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_base"):
    with ui.run_guard("The extraction"):
        model, out = chat(), {}
        with st.status("Extracting three specs…", expanded=True) as status:
            for label, text in cs.REQUESTS.items():
                status.write(f"Request {label}: one model call")
                spec = cs.extract_task_spec(model, cs.TaskSpec, text, cs.DEFAULT_CONFIG)
                out[label] = {"spec": spec, "issues": cs.validate_task_spec(spec, cs.DEFAULT_CONFIG)}
            status.update(label="Done: 3 model calls", state="complete", expanded=False)
        lab["base"] = out
        ui.progress_done(LAB, "baseline")
st.caption("3 model calls, one per request.")
if "base" in lab:
    st.dataframe(pd.DataFrame([
        {"Request": label, "Expected task_type": cs.EXPECTED_TYPE[label], "Extracted task_type": run["spec"].task_type,
         "Match": "yes" if run["spec"].task_type == cs.EXPECTED_TYPE[label] else "no",
         "human_handoff": run["spec"].human_handoff, "open_questions": len(run["spec"].open_questions),
         "Validation notes": len(run["issues"])}
        for label, run in lab["base"].items()
    ]), hide_index=True, width="stretch")
    for tab, (label, run) in zip(st.tabs([f"Request {k}" for k in lab["base"]]), lab["base"].items()):
        with tab:
            show_spec(run["spec"], run["issues"])
    st.markdown(
        "This is live model output, so your labels may differ slightly from your neighbour's. What should be stable "
        "is the **shape**: every fact has a slot. With `allow_inference` off, anything the stakeholder did not say "
        "lands in `open_questions` instead of being guessed."
    )

# ---------------------------------------------------------------- ③ downstream
ui.step(3, "Downstream previews: same spec, four artifacts", "Run",
        "No model call here. The formatters only move fields into place. Pick a spec from step ② and look at what "
        "each tool gets.")
if "base" not in lab:
    st.info("Run step ② first.")
else:
    demo_label = request_picker(f"{LAB}_demo", default="B")
    show_previews(lab["base"][demo_label]["spec"])
    with st.expander("The Jira REST shape (`task_spec_to_jira_fields`)"):
        st.code(json.dumps(cs.task_spec_to_jira_fields(lab["base"][demo_label]["spec"]), indent=2,
                           ensure_ascii=False)[:2500], language="json")
    st.markdown(
        "Look at where each field went: `must_have` became checkboxes and `must:` labels, `exclusions` became "
        "guardrails, `human_handoff` decided the HITL line of the workflow brief. None of that needed a second model."
    )
    ui.progress_done(LAB, "previews")

# ---------------------------------------------------------------- ④ CONFIG
ui.step(4, "Change the config: policy, not just prompting", "Change",
        "`CONFIG` is the single place facilitators flip during class to show how **policy** shapes extractions. "
        "Flip one flag, rerun one request, compare with the reference run.")
CFG_KEYS = {name: f"{LAB}_cfg_{name}" for name in cs.DEFAULT_CONFIG}
for name, key in CFG_KEYS.items():
    ss.setdefault(key, cs.DEFAULT_CONFIG[name])
if lab.pop("apply_cfg_solution", False):       # set by "Use this" in the hint ladder
    ss[CFG_KEYS["allow_inference"]] = True
    ss[CFG_KEYS["collect_open_questions"]] = False
    ss[CFG_KEYS["require_must_have"]] = True
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.toggle("`allow_inference`", key=CFG_KEYS["allow_inference"],
              help="Off: do not guess, put unknowns in open_questions. On: the model may infer reasonable details.")
    st.toggle("`collect_open_questions`", key=CFG_KEYS["collect_open_questions"],
              help="On: list every important unresolved ambiguity. Off: only blocking unknowns.")
    st.toggle("`require_must_have`", key=CFG_KEYS["require_must_have"],
              help="Checked in Python after the extraction, by validate_task_spec. It is not part of the prompt.")
    cfg_label = request_picker(f"{LAB}_cfg_request", default="A")
config = {name: bool(ss[key]) for name, key in CFG_KEYS.items()}
with right:
    st.markdown("**Your `CONFIG`**")
    st.code("CONFIG: dict[str, Any] = {\n" + "".join(f'    "{k}": {v},\n' for k, v in config.items()) + "}",
            language="python")
    st.markdown("**The prompt lines it controls**")
    st.code("\n".join(line for line in cs.build_system_prompt(cs.TaskSpec, config).splitlines()
                      if line.startswith(("- Inference policy", "- Open questions policy"))), language="text")
    st.caption("`require_must_have` changes no prompt line. It decides whether an empty `must_have` is reported "
               "after the extraction.")
ui.hint_ladder(
    f"{LAB}_cfg",
    label="Not sure what to flip? Hints",
    hints=[
        "Change one flag at a time, otherwise you cannot tell which one caused the difference.",
        "`allow_inference` is the strongest one. With it off the prompt says *do not guess, put unknowns in "
        "open_questions*. With it on the model may fill in reasonable engineering details. Watch `open_questions` "
        "and `must_have`.",
        "Turn `allow_inference` on and `collect_open_questions` off, keep request A, and run. Expect fewer open "
        "questions and more items the stakeholder never said.",
    ],
    solution='CONFIG = {\n    "allow_inference": True,\n    "collect_open_questions": False,\n    "require_must_have": True,\n}',
    on_use=lambda: lab.__setitem__("apply_cfg_solution", True),
)
if st.button("Run with this CONFIG", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_cfg"):
    with ui.run_guard("The run"):
        base = baseline_for(cfg_label)
        mine = run_one(cs.TaskSpec, cs.REQUESTS[cfg_label], config, f"Request {cfg_label} with your CONFIG")
        lab["cfg_run"] = {"label": cfg_label, "config": dict(config), "base": base, "mine": mine}
        ui.progress_done(LAB, "config")
if config == cs.DEFAULT_CONFIG:
    st.caption("Nothing is changed yet: this would repeat the reference run. 1 model call (2 if you skipped step ②).")
if "cfg_run" in lab:
    run = lab["cfg_run"]
    st.markdown(f"**Request {run['label']}**  \n> {cs.REQUESTS[run['label']]}")
    side_by_side(f"Reference CONFIG  `{cs.DEFAULT_CONFIG}`", run["base"], f"Your CONFIG  `{run['config']}`", run["mine"])
    st.markdown(
        "Same schema, same request, same model. What moved is where uncertainty goes: into `open_questions` "
        "(abstain) or into the requirement lists (infer). Decide that per downstream tool. A ticket can carry open "
        "questions; a code generator that receives guesses will build them."
    )

# ---------------------------------------------------------------- ⑤ schema
ui.step(5, "Change the schema: what do the artifacts lose?", "Change",
        "This is the reference `TaskSpec`. **Strip it down** to something like `task_type` plus `details: list[str]` "
        "(the weak shape from step ①), rerun the extraction and look at the four artifacts again. You can also add a "
        'field, or extend a `Literal` (for example `"other"`).')
SCHEMA_KEY = f"{LAB}_schema"
left, right = st.columns([1.25, 1], gap="large")
with left:
    schema_text = code_input.editor(cs.REFERENCE_SCHEMA, SCHEMA_KEY, lines=(14, 30))
parsed = code_input.parse_model_classes(schema_text, validators=cs.editor_validators)
schema = cs.pick_schema(parsed.value) if parsed.ok else None
with right:
    if schema is not None:
        st.markdown(f"**`{schema.__name__}` as the lab reads it: {len(schema.model_fields)} fields**")
        st.dataframe(pd.DataFrame(
            [{"Field the formatters use": name, "Feeds": cs.DOWNSTREAM_USE[name],
              "In your schema": "yes" if cs.has(schema, name) else "no"} for name in cs.FORMATTER_FIELDS]
        ), hide_index=True, width="stretch", height=388)
        extra = [name for name in schema.model_fields if name not in cs.FORMATTER_FIELDS]
        if extra:
            st.caption(f"Fields no formatter has a role for: `{'`, `'.join(extra)}`. A downstream tool would have "
                       "to interpret them.")
        normaliser = "_normalize_tokens" in schema_text and "def _normalize_tokens" in schema_text
        st.caption("snake_case normaliser: " + ("**on**" if normaliser else "**off** (the method is gone)"))
ui.editor_feedback(parsed)
st.caption(
    "Nothing you type here is executed. The lab reads the field definitions and builds the model from them. "
    "Methods cannot be defined in the editor: `_normalize_tokens` is registered by name, so keeping the method "
    "attaches the notebook's snake_case normaliser (to whichever of the four token lists still exist) and deleting "
    "it switches the normaliser off."
)
if schema is not None:
    with st.expander(":material/description: The system prompt built from your schema"):
        st.code(cs.build_system_prompt(schema, cs.DEFAULT_CONFIG), language="text")
        st.caption("One slot line per field that exists, and only the rules whose fields exist.")
schema_label = request_picker(f"{LAB}_schema_request", default="B")
col1, col2, col3 = st.columns([1.2, 1.2, 1])
with col1:
    if st.button("Run with this schema", type="primary", icon=":material/play_arrow:", disabled=schema is None,
                 key=f"{LAB}_run_schema"):
        with ui.run_guard("The run"):
            base = baseline_for(schema_label)
            mine = run_one(schema, cs.REQUESTS[schema_label], cs.DEFAULT_CONFIG,
                           f"Request {schema_label} with your schema")
            lab["schema_run"] = {"label": schema_label, "base": base, "mine": mine, "text": schema_text}
            ui.progress_done(LAB, "schema")
with col2:
    if st.button("Put the weak schema in the editor", icon=":material/content_cut:", key=f"{LAB}_weak"):
        code_input.set_editor(SCHEMA_KEY, cs.WEAK_SCHEMA.strip())
        st.rerun()
with col3:
    ui.reset_button(SCHEMA_KEY, cs.REFERENCE_SCHEMA, label="Reset to the reference")
st.caption("This run uses the reference `CONFIG`, so the schema is the only thing that changes. "
           "1 model call (2 if you skipped step ②).")
if "schema_run" in lab:
    run = lab["schema_run"]
    mine = run["mine"]["spec"]
    if run["text"] != schema_text:
        st.caption("The result below is from an earlier version of the schema. Run again to update it.")
    st.markdown(f"**Request {run['label']}**  \n> {cs.REQUESTS[run['label']]}")
    side_by_side("Reference schema", run["base"], "Your schema", run["mine"])
    st.markdown("**The same four artifacts, from both specs**")
    show_previews(run["base"]["spec"], mine, ("Reference schema", "Your schema"))
    lost, loose = cs.missing_fields(mine), cs.unused_fields(mine)
    if lost:
        st.error(
            f"**{len(lost)} of {len(cs.FORMATTER_FIELDS)} slots are empty downstream:** `{'`, `'.join(lost)}`. "
            "The information did not disappear from the request. It is now inside free text"
            + (f" (`{'`, `'.join(loose)}`)" if loose else "") +
            ", and every tool after this one has to interpret that text again, or call another model to do it."
        )
    else:
        st.success("Every slot the formatters use is filled by your schema.")
ui.hint_ladder(
    f"{LAB}_schema",
    hints=[
        "A field is one line: `name: type`, optionally `= Field(description=...)`. Deleting the line removes the "
        "slot from the schema, from the prompt and from every artifact.",
        "Supported types here: `str`, `int`, `float`, `bool`, `list[str]`, `str | None`, `Literal[\"a\", \"b\"]`. "
        "Lists that may be empty need a default: `= Field(default_factory=list)`. The class must keep at least "
        "one field and inherit from `BaseModel`.",
        "To get back to a schema that fills every artifact you need the ten reference fields: `task_type`, "
        "`objective`, `priority`, `must_have`, `nice_to_have`, `exclusions`, `constraints`, `output_format`, "
        "`human_handoff`, `open_questions`, plus the `_normalize_tokens` method if you want snake_case tokens.",
    ],
    solution=cs.REFERENCE_SCHEMA,
    editor_key=SCHEMA_KEY,
    label="Editor error, or want the reference schema back? Hints",
)

# ---------------------------------------------------------------- ⑥ stretch: vocabulary
ui.step(6, "Stretch: vocabulary hints per `task_type`", "Change",
        "Tightening list tokens reduces drift when you integrate with fixed enums in Jira or internal routers. "
        "The stretch adds a block of preferred tokens to the system prompt. Schema and `CONFIG` stay as in the "
        "reference.")
left, right = st.columns([1, 1.1], gap="large")
with left:
    use_vocab = st.toggle("Add `TASK_VOCAB` to the system prompt", value=True, key=f"{LAB}_vocab")
    vocab_label = request_picker(f"{LAB}_vocab_request", default="A")
with right:
    ui.code_panel("The vocabulary and the prompt that carries it", [cs.build_system_prompt_with_vocab],
                  "```python\nTASK_VOCAB = " + json.dumps(cs.TASK_VOCAB, indent=2) + "\n```")
if st.button("Run and compare the tokens", type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_vocab"):
    with ui.run_guard("The run"):
        base = baseline_for(vocab_label)
        mine = run_one(cs.TaskSpec, cs.REQUESTS[vocab_label], cs.DEFAULT_CONFIG,
                       f"Request {vocab_label} {'with' if use_vocab else 'without'} TASK_VOCAB", vocab=use_vocab)
        lab["vocab_run"] = {"label": vocab_label, "vocab": use_vocab, "base": base, "mine": mine}
        ui.progress_done(LAB, "vocab")
st.caption("1 model call (2 if you skipped step ②)." + ("" if use_vocab else " With the toggle off this repeats "
           "the reference run, which shows how much the tokens drift from run to run on their own."))
if "vocab_run" in lab:
    run = lab["vocab_run"]
    suggested = {t for group in cs.TASK_VOCAB.get(cs.EXPECTED_TYPE[run["label"]], {}).values() for t in group}
    rows = []
    for title, r in (("Without extra vocab", run["base"]), ("With TASK_VOCAB" if run["vocab"] else "Second run, no vocab", run["mine"])):
        tokens = [*r["spec"].must_have, *r["spec"].exclusions]
        rows.append({"Run": title, "must_have": ", ".join(r["spec"].must_have) or "(empty)",
                     "exclusions": ", ".join(r["spec"].exclusions) or "(empty)",
                     "Tokens from the vocabulary": f"{sum(t in suggested for t in tokens)} of {len(tokens)}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        "Without hints the model invents a token for each requirement, and invents a slightly different one next "
        "time. With hints the tokens come from a list you control, which is what a Jira label set or a router "
        "enum needs. The prompt still says *obey user text*: a hint is not a requirement."
    )

# ---------------------------------------------------------------- ⑦ your own request
ui.step(7, "Your own messy request, and requests that fit no bucket", "Change",
        "Write a message the way a stakeholder would, or pick one of the appendix strings. Bug, research and "
        "multi-capability messages often fit none of `dashboard` / `chatbot` / `script`. You should see **honest** "
        "`open_questions` rather than a forced wrong `task_type`.")
OWN_KEY, SAMPLE_KEY, TIGHT_KEY = f"{LAB}_own_text", f"{LAB}_own_sample", f"{LAB}_own_tighten"
SAMPLES = {"Write your own": "", **cs.APPENDIX}
ss.setdefault(OWN_KEY, cs.APPENDIX["Bug-shaped"])
ss.setdefault(SAMPLE_KEY, "Bug-shaped")
if lab.pop("apply_own_solution", False):       # set by "Use this" in the hint ladder
    ss[SAMPLE_KEY] = "Agent-shaped"
    ss[OWN_KEY] = cs.APPENDIX["Agent-shaped"]
    ss[TIGHT_KEY] = True


def _fill_sample() -> None:
    if SAMPLES[ss[SAMPLE_KEY]]:
        ss[OWN_KEY] = SAMPLES[ss[SAMPLE_KEY]]


st.selectbox("Sample input", list(SAMPLES), key=SAMPLE_KEY, on_change=_fill_sample)
own_text = st.text_area("Stakeholder message", key=OWN_KEY, height=90, max_chars=cs.MAX_REQUEST_CHARS)
tighten = st.checkbox("Tighten the prompt: add the rule *use open_questions if none of the task types fits*",
                      key=TIGHT_KEY)
own_schema = schema or cs.TaskSpec
st.caption(
    f"This run uses the schema from step ⑤ (`{own_schema.__name__}`, {len(own_schema.model_fields)} fields"
    + ("" if schema is not None else "; the editor has an error, so the reference is used")
    + f") and the `CONFIG` from step ④ (`{config}`). 1 model call."
)
if st.button("Extract from this message", type="primary", icon=":material/play_arrow:",
             disabled=not own_text.strip(), key=f"{LAB}_run_own"):
    with ui.run_guard("The run"):
        lab["own_run"] = {**run_one(own_schema, own_text, config, "Your message", tighten=tighten),
                          "text": own_text, "tighten": tighten}
        ui.progress_done(LAB, "own")
if "own_run" in lab:
    run = lab["own_run"]
    st.markdown(f"> {run['text']}")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        show_spec(run["spec"], run["issues"])
    with right:
        questions = getattr(run["spec"], "open_questions", None)
        if questions is None:
            st.warning("This schema has no `open_questions` field, so the model has no place to say what it does "
                       "not know. It can only guess or leave things out.")
        elif questions:
            st.success(f"{len(questions)} open question(s). The model said what it does not know instead of "
                       "guessing.")
        else:
            st.warning("No open questions. If the message did not fit the `task_type` it got, the model forced a "
                       "bucket. Tick *Tighten the prompt* and run again.")
        st.markdown(
            "Ask yourself: does `TaskSpec` still hold, or do you need a different discriminant? The options are "
            "`task_type: \"other\"` (extend the `Literal` in step ⑤), a second model for bug vs feature vs "
            "research, or heavy use of `open_questions` and a human triage queue."
        )
    show_previews(run["spec"])
ui.hint_ladder(
    f"{LAB}_own",
    label="Not sure what to write? Hints",
    hints=[
        "Write it the way it arrives in Slack: one or two sentences, hedged, with a detail missing. The gaps are "
        "the interesting part.",
        "Use words such as *maybe*, *later* or *probably* and check that they land in `nice_to_have`, not in "
        "`must_have`. Leave out the output format and see whether it shows up as an open question.",
        "Pick the **Agent-shaped** sample and tick *Tighten the prompt*. The message describes an assistant with "
        "escalation, which is close to `chatbot` but more than that. Look at `task_type`, `human_handoff`, "
        "`exclusions` and `open_questions`.",
    ],
    solution=cs.APPENDIX["Agent-shaped"],
    solution_lang="text",
    on_use=lambda: lab.__setitem__("apply_own_solution", True),
)

# ---------------------------------------------------------------- ⑧ check yourself
ui.check_yourself([
    ("Why is `BadSpec` (`request` + `details: list[str]`) too weak for Jira, codegen, or an agent workflow builder?",
     "Because nothing in it has a role. A list of strings does not say which string is a requirement, which is an "
     "exclusion and which is an open question. Jira cannot build labels from it, a workflow builder cannot tell "
     "where the guardrail is, and codegen cannot tell what the output is. You saw it in step ⑤: the artifacts were "
     "full of *not captured by this schema*."),
    ("With the weak schema, what does a downstream tool still have to guess?",
     "Everything the reference schema names: priority, what is firm and what is optional, what must be refused, "
     "the output format, whether a person is needed, and what is still unknown. In practice that means a second "
     "model call per tool, each with its own interpretation."),
    ("You turned `allow_inference` on. What changed, and when is that the wrong setting?",
     "Unknowns moved out of `open_questions` and into the requirement lists as plausible guesses. That is "
     "convenient for a draft and wrong whenever the next step acts without a person reading it first: a guess in "
     "`must_have` looks exactly like a requirement."),
    ("`require_must_have` appears in no prompt line. What is it for?",
     "It is policy enforced in Python after the extraction. `validate_task_spec` reports an empty `must_have` no "
     "matter what the model wrote. Prompts ask; code checks. A contract needs both."),
    ("Why are `exclusions` and `nice_to_have` two fields and not one list of *other things*?",
     "They mean opposite things downstream. An exclusion is something the system must refuse or escalate, so it "
     "feeds guardrails and policy checks. A nice-to-have is hedged or later, so it feeds milestones. Merge them and "
     "the router no longer knows what to block."),
    ("The bug-shaped and research-shaped messages fit none of the three task types. What should the system do?",
     "Not force a bucket. Either extend the `Literal` with `\"other\"`, add a second model for bug vs feature vs "
     "research, or rely on `open_questions` and a human triage queue. If the model still forces a bucket, tighten "
     "the prompt: *use open_questions if none of dashboard/chatbot/script fits*."),
    ("The formatters are plain string formatting, with no second model call. Why does that matter?",
     "It is the test of the schema. If turning the spec into a ticket needs another model, the spec did not carry "
     "enough structure. When the formatter is boring, the handoff is deterministic and cheap, and it can be tested."),
])
ui.takeaway(
    "<b>Schemas are contracts between cognition and action.</b> The model's reasoning is probabilistic, so the "
    "schema decides what the next step may assume, the config decides the policy, and open questions are where the "
    "system says what it does not know. Good prompts discipline the model. Good schemas discipline the system."
)
