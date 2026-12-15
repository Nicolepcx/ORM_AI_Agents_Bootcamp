import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from core import code_input, llm
from core import system_map as sm
from core import ui
from labs import memory as mem

LAB = "d2s2_memory"
ss = st.session_state
lab = ss.setdefault(LAB, {})          # everything this page remembers for this browser session

ui.page_header(
    day=2, session=2,
    title="Episodic + procedural memory",
    subtitle=(
        "A checkpointer gives an agent memory of **one conversation**. Here you extend that agent with a **store**: "
        "after each tool runs, the tool name, arguments and result are saved as an **episode**, and a "
        "`record_routine` tool saves a **named, reusable checklist**. Later turns, also in a new conversation, "
        "get those memories back in the system prompt."
    ),
    minutes=15,
    notebook_path="hands_on/DAY_2_HANDS_ON_Session_2_langgraph_episodic_procedural.ipynb",
)
sm.where_this_fits(
    "d2s2",
    responsible="what the agent remembers beyond one conversation: when a memory is written, under which "
                "namespace, and how it comes back into the prompt.",
    builds_on="the stateful loop from Day 1 (messages, tools, checkpointer + `thread_id`).",
    breaks_without="starts every new conversation from zero, repeats tool work it has already done, and has to be "
                   "told your routines again each time.",
)
ui.task_card(
    task="Extend your agent by adding a simple episodic memory that stores each tool result and a procedural "
         "memory entry that records a small reusable routine",
    todos=[
        "**① Read the three kinds of memory** in this agent and the loop `agent → tools → persist_memories → agent`.",
        "**② Run two tool turns:** see the episode each one writes to the store.",
        "**③ Record a routine:** `record_routine` saves a named checklist as procedural memory.",
        "**④ Start a new thread** with the same `user_id`: the conversation is empty, the memories are not.",
        "**⑤ Inspect the store:** episodic rows and routines for the current user.",
        "**⑥ Change one thing:** switch `user_id` or `thread_id` and chat freely.",
        "**⑦ Check yourself.**",
    ],
    why=(
        "Memory is a design decision, not a database you bolt on.\n"
        "- **Thread memory** (checkpointer) is short-term: the messages of one `thread_id`.\n"
        "- **Episodic memory** preserves task history: which tool ran, with which arguments, and what came back.\n"
        "- **Procedural memory** encodes reusable routines: how you want a recurring task done.\n"
        "- **Retrieval shapes the next answer:** a memory only matters once it is searched for and injected "
        "into the prompt."
    ),
    remember="Memory is not storage, it is influence: what you write, under which key, and what you retrieve into "
             "the prompt decides how the agent behaves next time.",
)

if llm.needs_key():
    st.stop()


# ---------------------------------------------------------------- helpers
def runtime() -> dict:
    """This session's store, checkpointer and compiled graph. Built on first use."""
    if "app" not in lab:
        store, info = mem.build_store(llm.budget())
        trace: list = []
        lab.update(
            store=store, store_info=info, trace=trace, checkpointer=InMemorySaver(),
        )
        lab["app"] = mem.build_app(llm.chat_model(max_tokens=mem.MAX_TOKENS), store, lab["checkpointer"], trace)
    return lab


def run_live(thread_id: str, user_id: str, text: str, label: str) -> dict:
    """Run one turn with live node-by-node progress."""
    what = {"agent": "model call, after a store search", "tools": "tool runs", "persist_memories": "writes to the store"}
    with st.status(label, expanded=True) as status:
        rt = runtime()

        def on_step(n, node):
            status.write(f"step {n}: `{node}`  ({what.get(node, '')})")
        result = mem.run_turn(rt["app"], rt["store"], rt["trace"], thread_id, user_id, text, on_step=on_step)
        if result["error"]:
            status.update(label=f"Stopped by the recursion limit after {len(result['steps'])} steps", state="error")
        else:
            status.update(label=f"Done in {len(result['steps'])} steps", state="complete", expanded=False)
    return result


def episodes_table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame([{
        "tool_name": r.get("tool_name"), "args": str(r.get("args")), "result_preview": str(r.get("result_preview"))[:120],
        "summary": str(r.get("summary"))[:160], "created_at": r.get("created_at"), "key": r.get("key"),
    } for r in rows]), hide_index=True, width="stretch")


def routines_table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame([{
        "key": r.get("key"), "routine_name": r.get("routine_name"), "steps": str(r.get("steps"))[:300],
        "updated_at": r.get("updated_at"),
    } for r in rows]), hide_index=True, width="stretch")


def show_turn(result: dict) -> None:
    """Transcript, what was written, and what was retrieved and injected for one turn."""
    path = " → ".join(["START", *[f"`{n}`" for n, _ in result["steps"]], "…" if result["error"] else "END"])
    st.markdown(f"**Path through the graph:** {path}")
    st.caption(f"user_id = `{result['user_id']}` · thread_id = `{result['thread_id']}`")
    ui.metric_row([
        ("Messages in thread before", result["messages_before"]),
        ("Messages in thread after", result["messages_after"]),
        ("Episodes for this user", result["episodes_total"]),
        ("Routines for this user", result["routines_total"]),
    ])
    if result["error"]:
        st.error(f"The run was stopped: `{result['error']}`")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("**Transcript of this turn**")
        with st.container(border=True):
            ui.show_messages(result["new_messages"])
    with right:
        st.markdown("**What `persist_memories` wrote**")
        if result["wrote_episodes"]:
            st.caption(f"episodic, namespace `({result['user_id']!r}, 'tool_episodes')`")
            episodes_table(result["wrote_episodes"])
        if result["wrote_routines"]:
            st.caption(f"procedural, namespace `({result['user_id']!r}, 'routines')`")
            routines_table(result["wrote_routines"])
        if not result["wrote_episodes"] and not result["wrote_routines"]:
            st.caption("Nothing. No tool ran in this turn, so `persist_memories` was never reached.")
        st.markdown("**What `build_system_prompt` retrieved and injected**")
        prompts = result["prompts"]
        if prompts:
            st.caption("System prompt of the first model call of this turn:")
            st.code(prompts[0], language="markdown", wrap_lines=True)
            if len(prompts) > 1 and prompts[-1] != prompts[0]:
                st.caption("The prompt is rebuilt before every model call. After `persist_memories` ran, the last "
                           "model call of this same turn already saw the new memory:")
                st.code(prompts[-1], language="markdown", wrap_lines=True)


def turn_step(slot: str, label: str, default: str, thread_id: str, stage: str, disabled: bool = False,
              height: int = 68) -> None:
    """An editable, pre-filled user message with its run button and result."""
    text = st.text_area("User message", default, height=height, key=f"{LAB}_text_{slot}", max_chars=mem.MAX_TURN_CHARS)
    st.caption(f"user_id = `{mem.USER}` · thread_id = `{thread_id}`")
    if st.button(label, type="primary", icon=":material/play_arrow:", key=f"{LAB}_run_{slot}",
                 disabled=disabled or not text.strip()):
        with ui.run_guard("The turn"):
            lab[f"r_{slot}"] = run_live(thread_id, mem.USER, text, "Running the turn…")
            ui.progress_done(LAB, stage)
    if f"r_{slot}" in lab:
        show_turn(lab[f"r_{slot}"])


# ---------------------------------------------------------------- ① read
ui.step(1, "Three kinds of memory, one loop", "Read")
left, right = st.columns([1, 1.1], gap="large")
with left:
    st.markdown(
        "- **Thread memory** (short-term): `MessagesState` + `add_messages` + a **checkpointer**. "
        "The messages of one `thread_id`.\n"
        "- **Episodic memory:** after each tool runs, the **tool name + arguments + result** (trimmed) go into the "
        "LangGraph **store** under `(user_id, \"tool_episodes\")`, so later turns can retrieve similar past tool use.\n"
        "- **Procedural memory:** the `record_routine` tool saves a **named, reusable checklist** under "
        "`(user_id, \"routines\")`: how you want the agent to behave for a recurring task.\n"
        "- **The loop:** `agent` → `tools` → **`persist_memories`** → back to `agent`. Writing happens in its own "
        "node, right after the tools. Reading happens in `agent`, before every model call."
    )
with right:
    ui.show_graph(code_input.Wiring(
        nodes={"agent": "agent_node", "tools": "tool_node", "persist_memories": "persist_memories"},
        edges=[(code_input.START, "agent"), ("tools", "persist_memories"), ("persist_memories", "agent")],
        conditionals=[("agent", "route_after_agent", {"tools": "tools", code_input.END: code_input.END})],
    ))
    st.caption("Solid arrow: always taken. Dashed arrow: chosen by the router after each model call.")
ui.code_panel("The store, the context and the two namespaces",
              [mem.build_store, mem.AppContext, mem.ns_episodic, mem.ns_procedural],
              "`InMemoryStore` with an embedding index, so `store.search(..., query=...)` finds rows by meaning. "
              "`AppContext` carries the `user_id` into every node through `Runtime`; it is the first part of both namespaces.")
ui.code_panel("The tools", [t.func for t in mem.TOOLS],
              "`record_routine` itself only returns a confirmation. The write to the store happens in `persist_memories`.")
ui.code_panel("Writing: persist_memories", mem.persist_memories,
              "Runs after every `tools` step. It pairs each tool call with its result. A `record_routine` call becomes "
              "a routine (same key per name, so saving again overwrites); every other tool call becomes a new episode.")
ui.code_panel("Reading: build_system_prompt", mem.build_system_prompt,
              "Called before each model call. Episodes are searched with the user's latest message (top 4); "
              "routines are all listed. Both end up as plain text in the system prompt.")
ui.code_panel("Agent node, router and graph", [mem.route_after_agent, mem.build_app],
              "`context_schema=AppContext` is what lets you pass `context=AppContext(user_id=...)` on every run.")
ui.code_panel("The wiring, as in the notebook", mem.WIRING)
ui.note("The notebook calls `openai/gpt-5.4-nano`; the lab uses the course default model on OpenRouter. Embeddings are "
        f"`{llm.EMBED_MODEL}`, as in the notebook. The notebook keeps the store and the checkpointer as globals; here "
        "each browser session gets its own, so you only ever see your own memories. Runs are capped at "
        f"`recursion_limit={mem.RECURSION_LIMIT}` and messages at {mem.MAX_TURN_CHARS} characters.")

# ---------------------------------------------------------------- ② tool turns
ui.step(2, "Run two tool turns: each tool result becomes an episode", "Run",
        "Use the same `user_id` across turns so episodic and procedural rows accumulate in the store. "
        "Before you run, predict the path through the graph and what gets written.")
st.markdown("**Turn 1**")
turn_step("mult", "Run turn 1", mem.TURN_MULTIPLY, mem.THREAD, "turn1")
st.markdown("**Turn 2**")
turn_step("snake", "Run turn 2", mem.TURN_SNAKE, mem.THREAD, "turn2")
if lab.get("store_info", {}).get("error"):
    st.warning("The embedding model could not be reached, so the store uses the notebook's stub embedder. "
               "Everything still runs, but episode search is not semantic.")
if "r_mult" in lab and "r_snake" in lab:
    st.markdown(
        "Look at the injected prompt of turn 2: it already lists the `multiply_ints` episode from turn 1. "
        "Nobody asked for it. Retrieval runs before every model call."
    )

# ---------------------------------------------------------------- ③ routine
ui.step(3, "Record a routine: procedural memory", "Run",
        "A routine is a named checklist you want the agent to reuse. The model calls `record_routine`; "
        "`persist_memories` sees that call and stores it under `(user_id, \"routines\")`.")
turn_step("routine", "Run the routine turn", mem.TURN_ROUTINE, mem.THREAD, "routine", height=80)

# ---------------------------------------------------------------- ④ new thread
ui.step(4, "New thread, same user: what comes back?", "Run",
        f"This turn runs in a **new thread** (`{mem.NEW_THREAD}`). The checkpointer has no messages for it, so the "
        "agent has never seen your earlier turns as conversation. The `user_id` is the same.")
ready = any(k in lab for k in ("r_mult", "r_snake", "r_routine"))
if not ready:
    st.info("Run at least one turn in steps ② and ③ first, so there is something to remember.")
turn_step("recall", "Run in the new thread", mem.TURN_RECALL, mem.NEW_THREAD, "new_thread", disabled=not ready, height=80)
if "r_recall" in lab:
    st.markdown(
        "**Messages in thread before: 0.** The answer did not come from the conversation. It came from the system "
        "prompt: the stored routine and the recalled `multiply_ints` episode were injected by `build_system_prompt`. "
        "No tool had to run again."
    )

# ---------------------------------------------------------------- ⑤ inspect the store
ui.step(5, "Inspect the store", "Read",
        "Episodic tool rows: namespace `(user_id, \"tool_episodes\")`. Routines: `(user_id, \"routines\")`.")
if "store" in lab:
    episodes, routines = mem.store_rows(lab["store"], mem.USER)
    st.markdown(f"**Episodic rows for `{mem.USER}`** ({len(episodes)})")
    if episodes:
        episodes_table(episodes)
    else:
        st.caption("None yet.")
    st.markdown(f"**Routines for `{mem.USER}`** ({len(routines)})")
    if routines:
        routines_table(routines)
    else:
        st.caption("None yet.")
    info = lab["store_info"]
    calls = info["embedder"].calls if info.get("embedder") else 0
    st.caption(f"Index: `{info['model']}`, {info['dims']} dimensions · {calls} embedding requests so far "
               "(one per store search with a query, one per write).")
else:
    st.info("The store is created with your first run. Run a turn above, then come back here.")
ui.code_panel("How the notebook inspects the store", '''
    ctx = AppContext(user_id=USER)
    print("Episodic keys:", [i.key for i in STORE.search(ns_episodic(ctx), limit=5)])
    print("Routine keys:", [i.key for i in STORE.search(ns_procedural(ctx), limit=5)])
    for it in STORE.search(ns_procedural(ctx), limit=3):
        print(it.key, "=>", str(it.value.get("steps", it.value))[:220])
''')
if st.button("Start over: empty store and threads", icon=":material/restart_alt:", key=f"{LAB}_start_over"):
    for k in list(lab):
        lab.pop(k)
    st.rerun()

# ---------------------------------------------------------------- ⑥ change one thing
ui.step(6, "Change one thing: user_id and thread_id", "Change",
        "Two ids, two memories. `thread_id` selects the conversation in the **checkpointer**. `user_id` selects the "
        "namespaces in the **store**. Change one of them, ask the same question, and compare.")
USERS = [mem.USER, mem.OTHER_USER]
THREADS = [mem.THREAD, mem.NEW_THREAD, "a-brand-new-thread"]
pending = lab.pop("apply_ids", None)           # set by "Use this" in the hint ladder
if pending:
    ss[f"{LAB}_user"], ss[f"{LAB}_thread"] = pending
col_u, col_t = st.columns(2, gap="large")
with col_u:
    user_id = st.selectbox("user_id (store namespaces)", USERS, key=f"{LAB}_user", accept_new_options=True,
                           help="Pick one or type your own and press Enter.")
with col_t:
    thread_id = st.selectbox("thread_id (checkpointer)", THREADS, key=f"{LAB}_thread", accept_new_options=True,
                             help="Pick one or type your own and press Enter.")
user_id = (str(user_id or mem.USER)).strip()[:60] or mem.USER
thread_id = (str(thread_id or mem.THREAD)).strip()[:60] or mem.THREAD
if "store" in lab:
    eps, rts = mem.store_rows(lab["store"], user_id)
    ui.metric_row([
        ("Messages in thread", len(mem.thread_messages(lab["app"], thread_id))),
        ("Episodes for this user", len(eps)),
        ("Routines for this user", len(rts)),
    ])
    st.caption(f"What this combination starts with: thread `{thread_id}` in the checkpointer, user `{user_id}` in the store.")
free_text = st.text_area("Your message", mem.TURN_FREE, height=68, key=f"{LAB}_text_free", max_chars=mem.MAX_TURN_CHARS)
ui.hint_ladder(
    f"{LAB}_ids",
    label="Not sure what to try? Hints",
    hints=[
        "Change only one id at a time, and keep the question the same. Then the difference in the answer has "
        "exactly one cause.",
        f"Start with the user: pick `{mem.OTHER_USER}` and a thread nobody has used yet. Look at the injected "
        "prompt: both memory blocks should be empty, because the namespaces start with the `user_id`.",
        f"Then try `{mem.OTHER_USER}` on `{mem.THREAD}`, the thread you used in steps ② and ③. The store has "
        "nothing for this user, but the checkpointer still returns the old messages: thread memory is keyed by "
        "`thread_id` only.",
    ],
    solution=f'user_id = "{mem.OTHER_USER}"\nthread_id = "a-brand-new-thread"',
    on_use=lambda: lab.__setitem__("apply_ids", (mem.OTHER_USER, "a-brand-new-thread")),
)
if st.button("Send", type="primary", icon=":material/send:", key=f"{LAB}_run_free", disabled=not free_text.strip()):
    with ui.run_guard("The turn"):
        lab["r_free"] = run_live(thread_id, user_id, free_text, "Running the turn…")
        ui.progress_done(LAB, "change")
        lab["refresh"] = True
if lab.pop("refresh", False):
    st.rerun()                                 # so the counters above show the state after this turn
if "r_free" in lab:
    show_turn(lab["r_free"])
    r = lab["r_free"]
    if r["user_id"] != mem.USER and r["thread_id"] == mem.THREAD and r["messages_before"]:
        st.warning(
            f"`{r['user_id']}` has no memories in the store, but the thread `{mem.THREAD}` already held "
            f"{r['messages_before']} messages. The checkpointer does not know about users. In a real system the "
            "`thread_id` must be tied to the user, or one user can read another user's conversation."
        )
    elif r["user_id"] != mem.USER and not r["episodes_total"] and not r["routines_total"]:
        st.success("A different user sees none of the memories: both blocks in the injected prompt are empty.")
    with st.expander("Every namespace in the store"):
        st.dataframe(pd.DataFrame(mem.namespace_counts(lab["store"])), hide_index=True, width="stretch")

# ---------------------------------------------------------------- ⑦ check yourself
ui.check_yourself([
    ("In step ④ the new thread had 0 messages, yet the agent knew your routine. Where did that come from?",
     "From the **store**, not the conversation. `build_system_prompt` listed the routines under "
     "`(user_id, \"routines\")` and searched `(user_id, \"tool_episodes\")` with your message, then put both into "
     "the system prompt. The checkpointer had nothing for that `thread_id`."),
    ("`record_routine` only returns a small JSON confirmation. So who saves the routine?",
     "`persist_memories`. It runs after every `tools` step, sees a tool call named `record_routine`, and writes "
     "`{routine_name, steps, updated_at}` under the key `routine_<name>`. The tool is the model's way to *ask* for "
     "a memory; the node decides what is stored and where."),
    ("What happens if you record a routine with the same name twice? And the same multiplication twice?",
     "The routine is **overwritten**: its key is `routine_<name>`. The multiplication gives **two** episodes: each "
     "episode gets a fresh `uuid4` key. That is a design choice per memory type: routines are current truth, "
     "episodes are history."),
    ("You switched `user_id` but kept the old `thread_id`. What did the agent still know, and why?",
     "Everything that was said in that thread. Thread memory is keyed by `thread_id` only; only the store is "
     "namespaced by `user_id`. Each memory has its own key, and you are responsible for both."),
    ("Episodes are retrieved with `limit=4`. What does that mean once a user has 500 episodes?",
     "Only the four rows closest in meaning to the current message reach the prompt. The agent's behaviour then "
     "depends on retrieval quality: what you embed (`fields`), what you query with, and how many rows you inject. "
     "Memory that is stored but never retrieved has no influence."),
    ("Anything a tool returns is stored and later injected into the system prompt. What is the risk?",
     "A wrong or malicious tool result becomes a durable memory and is replayed into future prompts, in other "
     "threads too. Memory can be poisoned. Validate before you write, keep what you store small, and treat "
     "retrieved memories as data. Session 5 comes back to this."),
])
ui.takeaway(
    "<b>Memory is not storage. It is influence.</b> Thread memory keeps one conversation, episodic memory preserves "
    "what the tools did, procedural memory keeps reusable routines. What you write, under which namespace, and what "
    "you retrieve into the prompt shapes every later answer."
)
