# AI Agents Bootcamp: course lab app

A Streamlit companion to the hands-on notebooks of both days. Every page follows the notebook's own path:
read what the piece does, run it against a real model, change one thing and compare, check yourself.
Where attendees edit something there are hints in stages, ending in the solution, so nobody gets stuck.
The notebooks stay the "take it home" version.

| Page | Notebook | Needs |
|---|---|---|
| Start here, Day 1 overview, Day 2 overview | | nothing (the system map: how the sessions fit into one agent system) |
| D1 · 1 Stateful agent, one tool | `DAY_1_HANDS_ON_SESSION_1_langgraph_web_search` | OpenRouter (chat + web search) |
| D1 · 2 Planner + judge | `DAY_1_HANDS_ON_SESSION_2_ToT` | OpenRouter (chat + web search) |
| D1 · 3 Human-in-the-loop | `DAY_1_HANDS_ON_SESSION_3_HITL` | OpenRouter |
| D1 · 4 One agent to a team | `DAY_1_HANDS_ON_SESSION_4_hierarchical_agent_teams` | OpenRouter (chat + web search); skills bundled in `labs/data/` |
| D1 · 5 Communication patterns | `DAY_1_HANDS_ON_SESSION_5_communication_patterns_exchange` | OpenRouter |
| D2 · 1a Chaos to structure | `DAY_2_HANDS_ON_SESSION_1_stakeholder_chaos_to_structure` | OpenRouter |
| D2 · 1b The JSON trap | `DAY_2_HANDS_ON_SESSION_1_structured_spec_langgraph` | OpenRouter |
| D2 · 2 Agent memory | `DAY_2_HANDS_ON_Session_2_langgraph_episodic_procedural` | OpenRouter (chat + embeddings) |
| D2 · 3 Thinking, dense vs MoE | `DAY_2_HANDS_ON_SESSION_3_planner_thinking` | OpenRouter (Qwen planners, see below) |
| D2 · 4 Logging + checkpoints | `DAY_2_HANDS_ON_SESSION_4_langgraph_logging_checkpointing` | OpenRouter |
| D2 · 5 Unsafe scenarios | `DAY_2_HANDS_ON_DISCUSSION_Session_5_Unsafe_Agent_Scenarios` | nothing (mocked, no model calls) |

## Models

Everything runs through OpenRouter on one key.

| Role | Model | Set in |
|---|---|---|
| Default for every lab | `openai/gpt-6-luna-pro` | `core/llm.py` (`MODEL_DEFAULT`) |
| Small model (generator in D1·2, web search) | `openai/gpt-6-luna` | `core/llm.py` (`MODEL_SMALL`) |
| Embeddings (D2·2) | `qwen/qwen3-embedding-4b` | `core/llm.py` (`EMBED_MODEL`) |
| D2·3 dense / MoE planner | `qwen/qwen3.6-27b` / `qwen/qwen3.6-35b-a3b` | `labs/planner_thinking.py` |
| D2·3 reasoning-first planner | `qwen/qwen3.8-max-0902` (the notebook's `qwen/qwen3-max-thinking` was retired by OpenRouter on 9 Oct 2026) | `labs/planner_thinking.py` |
| D2·3 executor | `openai/gpt-5.4-nano` | `labs/planner_thinking.py` |

Web search: the notebooks call OpenAI's Responses API `web_search`. The lab uses OpenRouter's
`openrouter:web_search` server tool instead (`core/websearch.py`), with the same domain and location options.
A search costs roughly 1 to 2 cents.


## Run locally

```bash
cd course_app
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ALLOW_NO_PASSWORD=1 .venv/bin/streamlit run app.py
```

## Access control and budget

| Env var | What it does |
|---|---|
| `COURSE_PASSWORD` | Shared password you announce in class. Without it the app refuses everyone. Avoid `"` and `\` in it. |
| `ACCESS_UNTIL` | ISO timestamp for the end of day two, e.g. `2026-12-18T19:00:00+01:00`. After it the app shows "lab closed" to everyone. |
| `ALLOW_NO_PASSWORD=1` | Local development only. |
| `OPENROUTER_API_KEY` | Needed by all model pages. Locally put it in `course_app/.env` (gitignored); `deploy.sh` reads it from there. Give the key a credit limit on OpenRouter. |
| `LLM_MAX_CALLS_SESSION` / `LLM_MAX_CALLS_TOTAL` | Model-call caps per browser session (default 400) and per server process (default 30000). Web searches and embedding calls count too. |

