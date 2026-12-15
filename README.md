![OReilly_logo_rgb.png](resources%2FOReilly_logo_rgb.png)

This repository contains the hands-on exercises for the O’Reilly Live Event:

# AI Agents Bootcamp – Designing and Deploying Enterprise Agentic Systems

## Repository Structure

```
.
├── hands_on/    # Hands-on notebooks (one or two per session)
├── demo/        # Demo notebooks shown live
├── course_app/  # Guided lab app (Streamlit) for the hands-on exercises
└── README.md
```

**Jump to:** [all notebooks with Open-in-Colab links](#notebooks) · [running the notebooks](#running-the-notebooks)

---

# Day 1 – Foundations and Multi-Agent Design

## 1. From Stateless LLM to Stateful Agent

**Concepts**

- State machines and typed state
- Tool integration in LangGraph
- Deterministic control flow

**Exercise**

Build a minimal stateful agent with one tool.


---

## 2. Structured Reasoning and Test-Time Intelligence

**Concepts**

- Chain of Thought and ReAct
- Planner–executor vs unified agents
- Test-time compute tradeoffs
- Error propagation and validation

**Exercise**

Compare a simple agent with a planner–judge setup.



---

## 3. Human-in-the-Loop Safeguards

**Concepts**

- Autonomy vs oversight
- Checkpointing and state inspection
- Interrupt and resume patterns

**Exercise**

Insert a human approval gate into your workflow.



---

## 4. From Single Agent to Multi-Agent System

**Concepts**

- Supervisor-based architectures
- Role separation
- Delegation and task routing

**Exercise**

Transform a single-agent workflow into a two-agent system.



---

## 5. Communication Patterns in MAS

**Concepts**

- Message passing vs shared memory
- Event-driven coordination
- Handoff reliability

**Exercise**

Swap a communication strategy and observe system behavior changes.



---

# Day 2 – Production-Ready Systems

## 6. Structured Data and MCP

**Concepts**

- Schema-based prompting
- Pydantic validation
- Model Context Protocol (MCP)

**Exercise**

Turn free-form input into validated structured tool calls.



---

## 7. Memory and Context Strategy

**Concepts**

- Episodic vs procedural memory
- Checkpointing
- Context engineering

**Exercise**

Add simple episodic and procedural memory to your agent.



---

## 8. Model and Architecture Tradeoffs

**Concepts**

- Planner vs unified agents
- Thinking vs non-thinking modes
- Dense vs MoE models
- KV cache considerations

**Exercise**

Switch planning modes and compare latency and decision quality.



---

## 9. Observability and Evaluation

**Concepts**

- Logging state transitions
- Monitoring workflows
- Task-specific evaluation

**Exercise**

Add logging hooks and compare two workflow runs.



---

## 10. Security and Guardrails

**Concepts**

- Tool misuse and memory poisoning
- Schema enforcement
- Secure execution patterns

**Exercise**

Add policy checks and validation to an existing workflow.




---

## Notebooks

Every notebook opens directly in Google Colab: click the **Open In Colab** badge next to it. Each session has demo notebooks (shown live) and hands-on notebooks (yours to run and change).

### Day 1 – Foundations and Multi-Agent Design

#### Session 1 — From Stateless LLM to Stateful Agent

**Hands-on**

| Notebook | Colab |
|---|---|
| Stateful LangGraph agent with web search | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_1_HANDS_ON_SESSION_1_langgraph_web_search.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| LLM state: from stateless calls to a stateful agent | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_1_LLM_state.ipynb) |

#### Session 2 — Structured Reasoning and Test-Time Intelligence

**Hands-on**

| Notebook | Colab |
|---|---|
| Tree of Thoughts (ToT): planner and judge | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_1_HANDS_ON_SESSION_2_ToT.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Chain of Thought (CoT) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_2_CoT.ipynb) |
| ReAct | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_2_react.ipynb) |

#### Session 3 — Human-in-the-Loop Safeguards

**Hands-on**

| Notebook | Colab |
|---|---|
| Human approval gates (HITL) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_1_HANDS_ON_SESSION_3_HITL.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Human-in-the-loop (HITL) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_3_HITL.ipynb) |

#### Session 4 — From Single Agent to Multi-Agent System

**Hands-on**

| Notebook | Colab |
|---|---|
| Hierarchical agent teams | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_1_HANDS_ON_SESSION_4_hierarchical_agent_teams.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Hierarchical agent teams | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_4_hierarchical_agent_teams.ipynb) |
| Swarms | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_4_swarms.ipynb) |

#### Session 5 — Communication Patterns in MAS

**Hands-on**

| Notebook | Colab |
|---|---|
| Swapping communication patterns | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_1_HANDS_ON_SESSION_5_communication_patterns_exchange.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Communication patterns | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_1_DEMO_SESSION_5_communication_patterns.ipynb) |

### Day 2 – Production-Ready Systems

#### Session 1 — Structured Data and MCP

**Hands-on**

| Notebook | Colab |
|---|---|
| Stakeholder chaos to structure | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_SESSION_1_stakeholder_chaos_to_structure.ipynb) |
| Structured spec with LangGraph | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_SESSION_1_structured_spec_langgraph.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| arXiv MCP + LangExtract + Pydantic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_SESSION_1_arxiv_mcp_langextract_pydantic.ipynb) |
| Multimodal RAG pipeline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_session_01_Multimodal_RAG_Pipeline.ipynb) |

#### Session 2 — Memory and Context Strategy

**Hands-on**

| Notebook | Colab |
|---|---|
| Episodic and procedural memory | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_Session_2_langgraph_episodic_procedural.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| LangGraph memory types | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_2_langgraph_memory_types.ipynb) |

#### Session 3 — Model and Architecture Tradeoffs

**Hands-on**

| Notebook | Colab |
|---|---|
| Planner thinking modes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_SESSION_3_planner_thinking.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Planner thinking vs unified deep research | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_3_langgraph_planner_thinking_vs_unified_deep_research.ipynb) |

#### Session 4 — Observability and Evaluation

**Hands-on**

| Notebook | Colab |
|---|---|
| Logging and checkpointing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_SESSION_4_langgraph_logging_checkpointing.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| Evaluation harness | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_4_eval_harness.ipynb) |
| External evaluation pipelines (Langfuse) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_4_external_evaluation_pipelines_Langfuse.ipynb) |
| External evaluation pipelines (LangSmith) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_4_external_evaluation_pipelines_langsmith.ipynb) |
| RULER trace and answer ranking (LangSmith) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_4_ruler_trace_answer_ranking_langsmith.ipynb) |

#### Session 5 — Security and Guardrails

**Hands-on**

| Notebook | Colab |
|---|---|
| Unsafe agent scenarios (discussion) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/hands_on/DAY_2_HANDS_ON_DISCUSSION_Session_5_Unsafe_Agent_Scenarios.ipynb) |

**Demos**

| Notebook | Colab |
|---|---|
| A2A + MCP, governed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_5_A2A_MCP_Governed.ipynb) |
| OWASP ASI 2026 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicolepcx/ORM_AI_Agents_Bootcamp/blob/main/demo/DAY_2_DEMO_Session_5_OWASP_ASI_2026.ipynb) |

## Running the Notebooks

All notebooks are designed for **Google Colab**.

1. Click the **Open In Colab** badge for any notebook above
2. Add your API tokens when prompted
3. Run the cells sequentially

### Using OpenRouter

The notebooks can use OpenRouter through LangChain’s `ChatOpenAI` integration by specifying the OpenRouter API endpoint:

```python
from langchain_openai import ChatOpenAI

LLM = ChatOpenAI(
    model=OPENROUTER_MODEL,
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    temperature=0,
)
```

Use the OpenRouter model identifier shown on the model’s OpenRouter page, for example:

```text
openai/gpt-5.4-nano
```

### Configuring API Keys

Never commit API keys to the repository.

The notebooks support loading configuration from a `.env` file:

```python
from dotenv import load_dotenv
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-5.4-nano",
)
```

#### Option 1: Create a `.env` File

In Colab environments that provide terminal access, such as some paid Colab plans, create a `.env` file in the notebook’s working directory:

```bash
cat <<'EOF' > .env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_key_here
OPENROUTER_MODEL=openai/gpt-5.4-nano
EOF
```

Replace `your_openrouter_key_here` with your actual API key.

To use OpenAI directly instead, the file could contain:

```bash
cat <<'EOF' > .env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_key_here
OPENAI_MODEL=gpt-5.4-nano-2026-03-17
EOF
```

#### Option 2: Create the `.env` File from a Notebook Cell

When terminal access is unavailable, create the file from a Colab code cell:

```python
from pathlib import Path

Path(".env").write_text(
    """
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_key_here
OPENROUTER_MODEL=openai/gpt-5.4-nano
""".strip()
)
```

Then load it:

```python
from dotenv import load_dotenv

load_dotenv(override=True)
```

#### Option 3: Set Environment Variables Directly

For a temporary Colab session, environment variables can also be set directly in a notebook cell:

```python
%env LLM_PROVIDER=openrouter
%env OPENROUTER_API_KEY=your_openrouter_key_here
%env OPENROUTER_MODEL=openai/gpt-5.4-nano
```

These values exist only for the current Colab runtime and must be entered again after the runtime is restarted.

---

Design deliberately.  
Deploy responsibly.

