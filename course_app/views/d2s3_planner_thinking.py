import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import planner_thinking as pt

LAB = "d2s3_planner_thinking"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session
MAX_EDIT_RUNS = 8                     # rows kept in the "your edits" part of the comparison table

ui.page_header(
    day=2, session=3,
    title="Thinking vs no-thinking, dense vs MoE",
    subtitle=(
        "A two-node workflow, `plan -> execute`. The executor never changes. You change only the **planner**: "
        "first its **thinking mode**, then its **architecture** (a dense model against a smaller MoE model), "
        "and you measure what each choice does to latency, tokens, cost and the plan."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_SESSION_3_planner_thinking.ipynb",
)
sm.where_this_fits(
    "d2s3",
    responsible="deciding which model does which job in the workflow, and how much thinking each call may buy.",
    builds_on="the planner and judge pattern of Day 1 (Session 2) and the validated handoffs of Day 2 (Session 1): "
              "the plan is a schema-checked contract between two nodes.",
    breaks_without="runs every step on one model at one setting: it pays for thinking where none is needed and "
                   "gets shallow plans where thinking would have helped.",
)
ui.task_card(
    task="Modify a predefined workflow by switching the planning component between thinking and no thinking modes "
         "and observe the change in latency and decision quality; run the same workflow with a dense model and a "
         "smaller MoE model to compare behavior",
    todos=[
        "**① Read** why `extra_body` matters on OpenRouter, and the reasoning knobs.",
        "**② Look up** which knobs each of the four models accepts (optional).",
        "**③ Read the workflow:** the Plan schema, the parse and repair path, the `plan -> execute` graph.",
        "**④ Run Experiment A:** the same dense planner with thinking off and on, then a reasoning-first model.",
        "**⑤ Change the thinking mode:** edit the two `extra_body` dicts, run again and compare.",
        "**⑥ Run Experiment B:** dense against MoE under the same reasoning policy.",
        "**⑦ Check yourself.**",
    ],
    why=(
        "Model choice is an architectural decision, and thinking is a dial on it.\n"
        "- **Latency usually rises** when the model deliberates before it emits the final JSON.\n"
        "- **Quality may improve** for decomposition tasks. You have to measure both: wall time and the plan.\n"
        "- **Reasoning tokens are output tokens.** They are billed as output and they count against `max_tokens`.\n"
        "- **Dense vs MoE** changes throughput: a mixture-of-experts model activates only part of its weights per token."
    ),
    remember="Thinking is a setting you choose per component, not a property of the system. Measure what it costs "
             "in time and tokens, and what it buys in the output, before you switch it on everywhere.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def new_app():
    """The notebook's graph, bound to the shared OpenRouter client and this session's call budget."""
    client = llm.client().with_options(timeout=pt.REQUEST_TIMEOUT_S, max_retries=1)
    return pt.build_app(client, llm.budget())


def run_live(label: str, model: str, extra: dict | None, topic: str) -> dict | None:
    """One labelled run with live node-by-node progress. Returns None if the run failed."""
    result = None
    with ui.run_guard(f"The run `{label}`"):
        with st.status(f"Running `{label}` on `{model}`…", expanded=True) as status:
            status.write(f"`extra_body` = `{json.dumps(extra or {})}`")

            def on_step(node, payload):
                if node == "plan":
                    meta = payload.get("plan_meta") or {}
                    head = meta.get("usage_head") or {}
                    status.write(f"`plan` done in {meta.get('wall_s', 0):.1f} s · "
                                 f"{head.get('reasoning_tokens') or 0} reasoning tokens"
                                 + (" · JSON repair call used" if meta.get("json_repair_used") else ""))
                else:
                    status.write(f"`execute` done in {(payload.get('execute_meta') or {}).get('wall_s', 0):.1f} s")

            try:
                result = pt.run_labeled(new_app(), topic, label, model, extra, on_step=on_step)
            except Exception:
                status.update(label=f"`{label}` stopped with an error", state="error")
                raise
            status.update(label=f"`{label}` done in {result['wall_total_s']:.1f} s", state="complete", expanded=False)
    return result


def comparison_table(runs: list[dict]) -> None:
    df = pd.DataFrame([pt.summary_row(r) for r in runs])
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={
            "plan_s": st.column_config.NumberColumn("plan_s", help="Wall time of the planner node", format="%.1f"),
            "wall_total_s": st.column_config.NumberColumn("wall_total_s", help="Planner + executor", format="%.1f"),
            "cost_usd": st.column_config.NumberColumn("cost_usd", help="Planner call, from OpenRouter usage accounting",
                                                      format="$%.5f"),
            "finish": st.column_config.TextColumn("finish", help="`length` means max_tokens cut the planner off"),
            "repair": st.column_config.CheckboxColumn("repair", help="The JSON repair call was needed"),
        },
    )


def show_run(r: dict) -> None:
    meta, plan = r["plan_meta"], r["plan"]
    head = meta.get("usage_head") or {}
    with st.expander(f"`{r['label']}` · plan, executor summary and reasoning trace"):
        st.caption(f"planner `{r['planner_model']}` · `extra_body` = `{json.dumps(r['extra_body'])}` · "
                   f"usage: {json.dumps(head)}")
        for w in meta.get("warnings") or []:
            st.warning(w)
        if meta.get("finish_reason") == "length":
            st.warning(f"The planner hit `max_tokens` ({pt.PLANNER_MAX_TOKENS}). Thinking used up the budget before "
                       "the JSON was complete.")
        if meta.get("json_repair_used"):
            st.info("Planner JSON needed a repair pass via the executor model. That adds latency.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Plan** (validated against `Plan`)")
            st.markdown(f"*{plan['goal_restated']}*")
            st.markdown("**steps**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(plan["steps"], 1)))
            st.markdown("**checklist**\n" + "\n".join(f"- {s}" for s in plan["checklist"]))
            st.markdown("**risks**\n" + "\n".join(f"- {s}" for s in plan["risks"]))
        with right:
            st.markdown("**Executor summary** (`" + pt.EXECUTOR_MODEL + "`, thinking off)")
            with st.container(border=True):
                st.markdown(r["execution"] or "_(empty)_")
        if meta.get("reasoning"):
            st.markdown(f"**Reasoning trace** ({meta['reasoning_chars']} characters returned)")
            st.code(meta["reasoning"] + (" …" if meta["reasoning_chars"] > len(meta["reasoning"]) else ""),
                    language="text", wrap_lines=True, height=260)
        elif head.get("reasoning_tokens"):
            st.caption("The model used reasoning tokens but no trace was returned (for example with `exclude`).")
        else:
            st.caption("No reasoning trace: the planner did not think in this run.")


def edited_body(key: str, default_text: str, name: str, fallback: dict) -> tuple[dict, bool]:
    """A small literal editor for one `extra_body`. Returns (the dict to send, whether the edit is usable)."""
    text = code_input.editor(default_text, key, lines=(2, 6))
    parsed = code_input.parse_literal(text, dict, name=name)
    if parsed.ok:
        problem = pt.check_extra_body(parsed.value)
        if problem:
            parsed = code_input.Parsed(error=problem)
    if not parsed.ok:
        st.error(f"{parsed.error}\n\nUntil this is fixed, runs use the notebook's value "
                 f"`{json.dumps(fallback)}`. Open the hints below or reset.")
        return fallback, False
    return parsed.value, True


# ---------------------------------------------------------------- ① read
ui.step(1, "Why `extra_body` matters on OpenRouter", "Read")
st.markdown(
    "The OpenAI SDK has no first-class field for thinking, so provider-specific parameters ride along in "
    "**`extra_body`**, which the SDK merges into the request JSON. On OpenRouter the relevant key is a single "
    "normalised `reasoning` object, and OpenRouter translates it into whatever the underlying provider actually "
    "wants (`thinking_budget` for Qwen, `budget_tokens` for Anthropic, `reasoning_effort` for OpenAI, "
    "`thinkingLevel` for Gemini)."
)
st.code(
    'extra_body={"reasoning": {"effort": "medium"}}                 # thinking on\n'
    'extra_body={"reasoning": {"enabled": False}}                   # thinking off\n'
    'extra_body={"reasoning": {"max_tokens": 2000}}                 # explicit thinking budget\n'
    'extra_body={"reasoning": {"effort": "high", "exclude": True}}  # think, but hide the trace',
    language="python",
)
st.markdown(
    "| Key | Values | Notes |\n|-----|--------|-------|\n"
    "| `effort` | `max`, `xhigh`, `high`, `medium`, `low`, `minimal`, `none` | roughly 95 / 95 / 80 / 50 / 20 / 10 % "
    "of `max_tokens`; `none` disables thinking |\n"
    "| `max_tokens` | int | explicit budget. Use `effort` **or** `max_tokens`, never both |\n"
    "| `enabled` | bool | `true` = thinking at the provider default, `false` = off |\n"
    "| `exclude` | bool | model still thinks, but the trace is not returned |"
)
st.markdown(
    "Two things to watch:\n"
    "- **Reasoning tokens are output tokens.** They are billed as output and they count against `max_tokens`, so a "
    "thinking planner needs a bigger budget or it gets truncated before it reaches the JSON.\n"
    "- **Not every model accepts every key.** A model with mandatory reasoning rejects `effort: \"none\"`; a "
    "non-reasoning model rejects the block entirely. The `chat_create` wrapper retries once without `extra_body` "
    "instead of failing the run."
)
st.markdown(
    "| Role | Model slug | Why |\n|------|------------|-----|\n"
    f"| Dense planner | `{pt.PLANNER_MODEL_DENSE}` | 27B dense, hybrid thinking (can be switched off) |\n"
    f"| MoE planner | `{pt.PLANNER_MODEL_MOE}` | 35B total / 3B active, same family |\n"
    f"| Reasoning-first planner | `{pt.PLANNER_MODEL_THINKING}` | reasoning-first flagship, always thinks |\n"
    f"| Executor (fixed) | `{pt.EXECUTOR_MODEL}` | cheap second node, held constant |"
)
ui.code_panel("The `reasoning` block and the request wrapper", [pt.reasoning_body, pt.merge_extra, pt.chat_create],
              "`reasoning_body` builds the dict, `merge_extra` adds usage accounting to it, `chat_create` sends it.")
ui.note(f"The notebook's reasoning-first model `qwen/qwen3-max-thinking` was retired by OpenRouter on Oct 9 2026. "
        f"The lab uses its recommended successor `{pt.PLANNER_MODEL_THINKING}`.")
ui.note(f"Planner `max_tokens` is {pt.PLANNER_MAX_TOKENS} here (the notebook uses 8192). Thinking eats into that "
        "budget. The lab uses the shared course key, and every request counts against your session's call budget.")

# ---------------------------------------------------------------- ② catalog lookup
ui.step(2, "Which knobs does each model actually accept?", "Run",
        "Optional. `GET /api/v1/models` reports a `reasoning` block per model: the supported effort levels, whether "
        "thinking is on by default, and whether it is mandatory. It explains any *rejected extra_body* warning you "
        "may see later.")
if st.button("Look up the four models", icon=":material/search:", key=f"{LAB}_catalog"):
    with ui.run_guard("The catalog lookup"):
        with st.spinner("Reading the OpenRouter model catalog…"):
            lab["catalog"] = pt.reasoning_rows()
            lab["catalog_lines"] = [pt.describe_reasoning(m) for m in (
                pt.PLANNER_MODEL_DENSE, pt.PLANNER_MODEL_MOE, pt.PLANNER_MODEL_THINKING, pt.EXECUTOR_MODEL)]
        ui.progress_done(LAB, "catalog")
if "catalog" in lab:
    st.dataframe(pd.DataFrame(lab["catalog"]), hide_index=True, width="stretch")
    with st.expander("The same lookup as the notebook prints it"):
        st.code("\n".join(lab["catalog_lines"]), language="text", wrap_lines=True)
    st.markdown(
        "Read the `mandatory` and `on by default` columns. The two hybrid Qwen models think **by default** and can "
        "be switched off. The reasoning-first model cannot be switched off at all, and the executor is off unless "
        "you ask."
    )
ui.code_panel("The lookup", [pt._catalog, pt.describe_reasoning],
              "No model call, just the public catalog. It is about 1 MB, so the lab fetches it once per server process.")

# ---------------------------------------------------------------- ③ the workflow
ui.step(3, "The workflow: a schema-checked plan, then a fixed executor", "Read")
left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown(
        "- The **planner** should return **JSON**, possibly after a thinking block.\n"
        "- The code reads `message.content` first and falls back to `reasoning` / `reasoning_content` / "
        "`reasoning_details` when the visible answer is empty, strips leftover `<think>` fences, then parses.\n"
        "- If that still fails, a **repair** call uses the **user objective** plus the raw output, so `steps` stay "
        "real plan steps rather than meta-instructions about JSON. At most one repair call per plan.\n"
        "- The **executor** is deliberately simple: it turns the structured plan into a short Markdown summary "
        "using a **fixed** small model, with its own thinking switched off, so differences mostly reflect the "
        "**planner**."
    )
with right:
    st.graphviz_chart(
        'digraph G { rankdir=LR; bgcolor="transparent"; '
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#8a94a6", fillcolor="#f3f5f9"]; '
        'edge [color="#8a94a6"]; S [label="START", shape=oval, fillcolor="#e5e7eb"]; E [label="END", shape=oval, fillcolor="#e5e7eb"]; '
        'plan [label="plan\\n(the model you change)", fillcolor="#cfe2ff", color="#2f7de1", penwidth=2]; '
        'execute [label="execute\\n(fixed small model)"]; S -> plan -> execute -> E; }',
        width="stretch",
    )
    st.caption("Only the highlighted node changes between runs.")
ui.code_panel("The planner prompt and the `Plan` schema", [pt.Plan, pt.plan_quality_score],
              "The system prompt:\n```text\n" + pt.PLANNER_SYSTEM + "\n```\n"
              "`plan_quality_score` gives cheap automatic signals. It is **not** ground-truth quality.")
ui.code_panel("Parsing and repair", [pt._strip_think_tags, pt._assistant_parts, pt._extract_first_json_object,
                                    pt.parse_plan_from_model_text, pt.call_planner],
              "`call_planner` tries the visible answer, then the thinking trace, then one repair call.")
ui.code_panel("The graph and one labelled run", [pt.WorkflowState, pt.build_app, pt.run_labeled])

# ---------------------------------------------------------------- ④ experiment A
ui.step(4, "Experiment A: thinking off vs on vs a reasoning-first model", "Run",
        "Three runs of the same workflow on the same objective. Watch `reasoning_tokens` and `cost_usd`, "
        "not just wall time.")
topic = st.text_area("Objective handed to the planner (`TOPIC`)", pt.TOPIC, height=70, key=f"{LAB}_topic",
                     max_chars=600).strip() or pt.TOPIC
st.markdown(
    f"1. **No-thinking baseline:** `{pt.PLANNER_MODEL_DENSE}` with `{pt.THINKING_OFF}`. Note that \"no `extra_body`\" "
    "is *not* the same thing on a hybrid model: leave it out and the model may think anyway.\n"
    f"2. **Same model, thinking on:** `{pt.THINKING_ON}`.\n"
    f"3. **Reasoning-first model:** `{pt.PLANNER_MODEL_THINKING}`."
)
ui.note(f"For `{pt.PLANNER_MODEL_THINKING}` reasoning is mandatory and its default effort is `xhigh`. The notebook "
        f"runs its reasoning-first model at provider defaults; the lab sends `{pt.THINKING_MODEL_BODY}` to keep "
        "latency and cost in check.")
RUNS_A = [
    ("dense_thinking_off", pt.PLANNER_MODEL_DENSE, pt.THINKING_OFF, "1 · Dense, thinking off"),
    ("dense_thinking_on", pt.PLANNER_MODEL_DENSE, pt.THINKING_ON, "2 · Dense, thinking on"),
    ("thinking_model", pt.PLANNER_MODEL_THINKING, pt.THINKING_MODEL_BODY, "3 · Reasoning-first model"),
]
cols = st.columns(4)
to_run = []
for col, (label, model, extra, text) in zip(cols, RUNS_A):
    if col.button(text, key=f"{LAB}_run_{label}", icon=":material/play_arrow:", width="stretch"):
        to_run = [(label, model, extra)]
if cols[3].button("Run all three", key=f"{LAB}_run_all_a", type="primary", icon=":material/playlist_play:",
                  width="stretch"):
    to_run = [(label, model, extra) for label, model, extra, _ in RUNS_A]
results_a = lab.setdefault("a", {})
for label, model, extra in to_run:
    r = run_live(label, model, extra, topic)
    if r:
        results_a[label] = r
        ui.progress_done(LAB, f"A_{label}")
st.caption("Each run is 2 model requests (planner + executor), 3 if the plan needs the repair call. "
           "The reasoning-first run usually takes the longest, about 20 to 40 s.")
runs_a = [results_a[label] for label, *_ in RUNS_A if label in results_a]
if runs_a:
    comparison_table(runs_a)
    for r in runs_a:
        show_run(r)
if len(runs_a) == 3:
    st.markdown(
        "Compare the first two rows: same model, same prompt, one dict changed. The thinking run pays for its "
        "`reasoning_tokens` in `completion_tokens`, in `cost_usd` and usually in `plan_s`. Now open the plans and "
        "judge for yourself whether the plan got better. The structural score often barely moves."
    )

# ---------------------------------------------------------------- ⑤ change the thinking mode
ui.step(5, "Change the thinking mode of the planner", "Change",
        "These are the two named policies from the notebook. Edit either dict, run the dense planner with it, and "
        "compare against your Experiment A rows. Things to try: an explicit thinking budget such as "
        "`{\"reasoning\": {\"max_tokens\": 500}}`, another `effort` (`low`, or `high` to watch thinking use up the "
        "whole completion budget), `\"exclude\": True`, or an empty `{}` to see the provider default.")
OFF_KEY, ON_KEY = f"{LAB}_off", f"{LAB}_on"
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**`THINKING_OFF`**")
    off_body, off_ok = edited_body(OFF_KEY, pt.THINKING_OFF_TEXT, "THINKING_OFF", pt.THINKING_OFF)
    ui.reset_button(OFF_KEY, pt.THINKING_OFF_TEXT, label="Reset `THINKING_OFF`")
    run_off = st.button("Run dense with your `THINKING_OFF`", key=f"{LAB}_run_edit_off", type="primary",
                        icon=":material/play_arrow:")
    ui.hint_ladder(
        f"{LAB}_off",
        label="What counts as off? Hints",
        hints=[
            "On a hybrid model, off is something you have to say. If you send nothing, you get the provider "
            "default, and for this model the default is thinking **on**. Try `THINKING_OFF = {}` and look at "
            "`reasoning_tokens`.",
            "The dict has one key, `\"reasoning\"`, and its value is another dict. Two spellings switch thinking "
            "off: the `enabled` flag set to `False`, or `effort` set to `\"none\"`.",
            "The working value is a dict inside a dict: `\"reasoning\"` maps to `{\"enabled\": False}`. "
            "Python spelling, so `False` with a capital F.",
        ],
        solution=pt.THINKING_OFF_TEXT,
        editor_key=OFF_KEY,
    )
with right:
    st.markdown("**`THINKING_ON`**")
    on_body, on_ok = edited_body(ON_KEY, pt.THINKING_ON_TEXT, "THINKING_ON", pt.THINKING_ON)
    ui.reset_button(ON_KEY, pt.THINKING_ON_TEXT, label="Reset `THINKING_ON`")
    run_on = st.button("Run dense with your `THINKING_ON`", key=f"{LAB}_run_edit_on", type="primary",
                       icon=":material/play_arrow:")
    ui.hint_ladder(
        f"{LAB}_on",
        label="Not sure what to try? Hints",
        hints=[
            "You are buying thinking by the token. Ask: how little thinking still gives a plan you would accept? "
            "Turn the dial down and compare `reasoning_tokens`, `plan_s` and the plan itself.",
            "Two ways to turn it down: a lower `\"effort\"` (`low`, `minimal`), or replace `effort` with an explicit "
            "`\"max_tokens\"` thinking budget. Never both in one dict. The effort levels are a request (roughly "
            f"80 / 50 / 20 / 10 % of the planner's `max_tokens`, {pt.PLANNER_MAX_TOKENS} here), and providers do "
            "not all honour them the same way. Check `reasoning_tokens` to see what you really got.",
            "Give the planner an explicit budget: `\"reasoning\"` maps to `{\"max_tokens\": 500}`. Expect far fewer "
            "reasoning tokens than at `medium`, a faster planner node, and a plan that is hard to tell apart.",
        ],
        solution='THINKING_ON = {"reasoning": {"max_tokens": 500}}',
        editor_key=ON_KEY,
    )
edits = lab.setdefault("edits", [])
for clicked, name, body, model in ((run_off, "your_thinking_off", off_body, pt.PLANNER_MODEL_DENSE),
                                   (run_on, "your_thinking_on", on_body, pt.PLANNER_MODEL_DENSE)):
    if clicked:
        lab["edit_n"] = lab.get("edit_n", 0) + 1
        r = run_live(f"{name}_{lab['edit_n']}", model, body, topic)
        if r:
            edits.append(r)
            del edits[:-MAX_EDIT_RUNS]
            ui.progress_done(LAB, "edit")
if edits:
    st.markdown("**Experiment A and your edits, side by side**")
    comparison_table(runs_a + edits)
    for r in edits[-3:]:
        show_run(r)
    if st.button("Clear my edit runs", key=f"{LAB}_clear_edits", icon=":material/delete:"):
        lab["edits"] = []
        st.rerun()
    st.caption(f"The table keeps your last {MAX_EDIT_RUNS} edit runs; the last 3 can be opened. If a run shows "
               "`finish = length`, thinking used up `max_tokens` before the JSON was done.")

# ---------------------------------------------------------------- ⑥ experiment B
ui.step(6, "Experiment B: dense vs MoE planner, same reasoning policy", "Run",
        "Hold the executor and the reasoning policy fixed, and change only the planner: a **dense** 27B against a "
        "**35B MoE with 3B active parameters**.")
policy_name = st.radio(
    "`POLICY_B`, one shared reasoning policy for both planners",
    ["THINKING_OFF", "THINKING_ON"], horizontal=True, key=f"{LAB}_policy_b",
    help="These are the dicts from step 5, including your edits.",
)
policy_b = off_body if policy_name == "THINKING_OFF" else on_body
st.caption(f"`POLICY_B = {policy_name}` = `{json.dumps(policy_b)}`. Run with `THINKING_OFF` first, then flip to "
           "`THINKING_ON` and run again to see whether the MoE (3B active) closes the gap when it is allowed to think.")
if st.button("Run dense and MoE", key=f"{LAB}_run_b", type="primary", icon=":material/play_arrow:"):
    fresh = {}
    for label, model in (("planner_dense", pt.PLANNER_MODEL_DENSE), ("planner_moe", pt.PLANNER_MODEL_MOE)):
        r = run_live(label, model, policy_b, topic)
        if r:
            fresh[label] = r
    if fresh:
        lab["b"] = {"runs": fresh, "policy": policy_name}
        ui.progress_done(LAB, f"B_{policy_name}")
if "b" in lab:
    runs_b = list(lab["b"]["runs"].values())
    st.markdown(f"**Side by side** (policy: `{lab['b']['policy']}`)")
    comparison_table(runs_b)
    rows = [pt.summary_row(r) for r in runs_b]
    names = [f"{row['label']}<br>{row['planner'].split('/')[-1]}" for row in rows]
    colours = ["#2f7de1", "#d97706"][:len(rows)]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Planner latency (s)", "Reasoning tokens"))
    fig.add_trace(go.Bar(x=names, y=[row["plan_s"] for row in rows], marker_color=colours,
                         text=[f"{row['plan_s']:.1f}" for row in rows], textposition="outside", cliponaxis=False),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=[row["reasoning_tokens"] or 0 for row in rows], marker_color=colours,
                         text=[str(row["reasoning_tokens"] or 0) for row in rows], textposition="outside",
                         cliponaxis=False), row=1, col=2)
    fig.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch", key=f"{LAB}_chart_b")
    for r in runs_b:
        show_run(r)
    st.markdown(
        "Compare `plan_s` first, then open both plans. One run per model is a single sample: provider load moves "
        "latency by seconds, so run it twice before you draw a conclusion."
    )

# ---------------------------------------------------------------- ⑦ check yourself
ui.check_yourself([
    ("You delete `extra_body` from the dense planner's call. Is thinking now off?",
     "No. On a hybrid model, omitting `extra_body` gives you the provider default, which is often thinking **on**. "
     "Thinking off is a choice you have to make explicitly: `{\"reasoning\": {\"enabled\": False}}`."),
    ("The thinking run shows 2,000 reasoning tokens. Where else do they show up?",
     "Reasoning tokens are output tokens. They are inside `usage.completion_tokens`, they are billed at the output "
     "price (`cost_usd`), they add latency, and they count against `max_tokens`."),
    ("A thinking planner returns `finish = length` and the JSON repair call kicks in. What happened, and what are "
     "your two fixes?",
     "Thinking used up the completion budget before the model finished the JSON, so the plan was cut off mid-way. "
     "Either raise `max_tokens`, or cap the thinking (a lower `effort` or an explicit reasoning `max_tokens`)."),
    ("The MoE model has more parameters in total (35B) than the dense one (27B). Why can it still be quicker?",
     "Active parameters, not total parameters, drive MoE latency. Only about 3B are active per token. That is why "
     "a 35B-A3B model can be quicker than a 27B dense one while still trailing it on decomposition quality."),
    ("`plan_quality_score` is almost the same for every run. Does that mean thinking bought nothing?",
     "No. The score only counts steps, checks, risks and duplicates. It tells you the plan has the right shape, "
     "not whether it is a good plan. To judge quality you need a real evaluation: a rubric, a judge or a "
     "downstream task result. That is Session 4."),
    ("Where in an agent system would you switch thinking on, and where off?",
     "On where one decision steers many later steps and mistakes are expensive: planning, decomposition, "
     "judging. Off for narrow, high-volume steps with a clear contract: extraction, formatting, routing, and "
     "an executor like the one in this lab."),
])
ui.takeaway(
    "<b>What to take away.</b><ul>"
    "<li>On OpenRouter, thinking is one normalised parameter: <code>extra_body={\"reasoning\": {...}}</code>. You do "
    "not need per-model magic keys, and you can swap <code>qwen/...</code> for <code>anthropic/...</code> or "
    "<code>google/...</code> without touching the call site.</li>"
    "<li><b>Thinking off is a choice you have to make explicitly</b> on hybrid models. Omitting "
    "<code>extra_body</code> gives you the provider default, which is often thinking <b>on</b>.</li>"
    "<li>Reasoning tokens are output tokens: they show up in latency, in <code>usage.completion_tokens</code>, and "
    "in cost. Budget <code>max_tokens</code> accordingly, or the JSON gets truncated mid-plan.</li>"
    "<li>Active parameters, not total parameters, drive MoE latency, which is why a 35B-A3B model can be quicker "
    "than a 27B dense one while still trailing it on decomposition quality.</li></ul>"
)
