"""
AI Agents Bootcamp: course lab app.

Run locally:  ALLOW_NO_PASSWORD=1 streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from core.auth import is_authenticated, require_access
from core.ui import inject_css

st.set_page_config(page_title="AI Agents Bootcamp · Lab", page_icon=":material/smart_toy:", layout="wide")
inject_css()

HERE = Path(__file__).parent


def page(path: str, title: str, icon: str, url_path: str | None = None, default: bool = False):
    return st.Page(path, title=title, icon=icon, url_path=url_path, default=default) if (HERE / path).exists() else None


sections = {
    "Course": [
        page("views/home.py", "Start here", ":material/home:", default=True),
    ],
    "Day 1 · Building the agent": [
        page("views/day1_overview.py", "Overview", ":material/map:", "day-1"),
        page("views/d1s1_stateful_agent.py", "1 · Stateful agent, one tool", ":material/account_tree:", "stateful-agent"),
        page("views/d1s2_planner_judge.py", "2 · Planner + judge", ":material/psychology:", "planner-judge"),
        page("views/d1s3_hitl.py", "3 · Human-in-the-loop", ":material/front_hand:", "human-in-the-loop"),
        page("views/d1s4_multi_agent.py", "4 · One agent to a team", ":material/groups:", "multi-agent"),
        page("views/d1s5_communication.py", "5 · Communication patterns", ":material/forum:", "communication"),
    ],
    "Day 2 · Production-grade": [
        page("views/day2_overview.py", "Overview", ":material/map:", "day-2"),
        page("views/d2s1a_chaos_to_structure.py", "1a · Chaos to structure", ":material/schema:", "chaos-to-structure"),
        page("views/d2s1b_json_trap.py", "1b · The JSON trap", ":material/data_object:", "json-trap"),
        page("views/d2s2_memory.py", "2 · Agent memory", ":material/memory:", "memory"),
        page("views/d2s3_planner_thinking.py", "3 · Thinking, dense vs MoE", ":material/speed:", "planner-thinking"),
        page("views/d2s4_logging_checkpoints.py", "4 · Logging + checkpoints", ":material/monitoring:", "logging-checkpoints"),
        page("views/d2s5_unsafe_scenarios.py", "5 · Unsafe scenarios", ":material/shield:", "unsafe-scenarios"),
    ],
}
pages = {name: [p for p in items if p] for name, items in sections.items()}

# Resolve the page before the password gate so deep links survive the login.
current = st.navigation(pages, position="sidebar" if is_authenticated() else "hidden")
require_access()
current.run()
