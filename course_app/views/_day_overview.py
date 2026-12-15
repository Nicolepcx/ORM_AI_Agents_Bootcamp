"""Shared renderer for the two day-overview pages."""

import streamlit as st

from core import system_map as sm
from core import ui

INTRO = {
    1: (
        "Day 1 builds the agent itself, one engineering decision at a time. We start with the smallest thing that "
        "deserves the name (a model, **state** and one **tool** in an explicit control loop) and then add what a "
        "real system needs around it: **structured reasoning** before acting, a **human** where authority ends, "
        "a **team** once one agent carries too much, and a deliberate way for that team to **communicate**."
    ),
    2: (
        "Day 2 takes the agent from Day 1 and makes it something you can run in production. Inputs become "
        "**contracts** that every handoff re-checks, the agent gets **memory** that is designed and not accidental, "
        "each role gets the **right model** with the right amount of thinking, every transition becomes "
        "**observable**, and the whole system is **governed** against misuse."
    ),
}

HOW_TO_READ = {
    1: "Read the map left to right: a request enters, the agent loop decides and acts, and work fans out to other "
       "agents. The coloured blocks are today's sessions; the grey ones arrive on Day 2.",
    2: "Same map as Day 1. The coloured blocks are today's sessions: they sit at the boundaries of the Day 1 "
       "agent (what comes in, what it remembers, which model thinks, what we can see, what is allowed).",
}

ENGINEERING = {
    "d1s1": "Start from an explicit state machine. If you can't draw the control flow, you can't debug it.",
    "d1s2": "Spend extra model calls where they buy reliability, and judge a plan before executing it.",
    "d1s3": "Decide which actions need a person, pause there, and resume from saved state.",
    "d1s4": "Split responsibilities only when one agent's job gets too broad to inspect.",
    "d1s5": "Choose how agents exchange information on purpose: it sets context size, consistency and traceability.",
    "d2s1": "Turn free text into typed data, and validate again at every boundary it crosses.",
    "d2s2": "Design what is stored, when it is written and how it is retrieved, per user and per task.",
    "d2s3": "Assign models to roles and switch thinking on only where it pays for its latency.",
    "d2s4": "Log every state transition and keep checkpoints, so runs can be compared and replayed.",
    "d2s5": "Assume inputs, memory and tools can be turned against you, and layer the controls.",
}


def render(day: int) -> None:
    title, sub = sm.DAY_TITLES[day]
    st.caption(f"DAY {day} · OVERVIEW")
    st.title(f"Day {day}: {title}")
    st.markdown(INTRO[day])

    st.markdown("#### How today maps to engineering an AI agent")
    st.markdown(HOW_TO_READ[day])
    sm.show_map(day=day)

    st.markdown("#### Today's building blocks")
    for c in (c for c in sm.COMPONENTS.values() if c.day == day):
        with st.container(border=True):
            left, right = st.columns([1.25, 1], gap="large")
            with left:
                st.caption(f"SESSION {c.session} · {c.session_title.upper()}")
                st.markdown(f"### {c.name}")
                st.markdown(f"**The engineering question:** {c.question}")
                st.markdown(f"**In practice:** {ENGINEERING[c.id]}")
            with right:
                st.markdown("**Key takeaways**")
                st.markdown("\n".join(f"- {t}" for t in c.takeaways))
                for path, label in c.labs:
                    done = len(ui.progress_of(path.split("/")[-1].removesuffix(".py")))
                    ui.page_link(path, label=label, icon=":material/check_circle:" if done else ":material/play_circle:")

    other = 2 if day == 1 else 1
    ui.page_link(f"views/day{other}_overview.py", label=f"Day {other} overview: {sm.DAY_TITLES[other][0]}",
                 icon=":material/arrow_forward:" if day == 1 else ":material/arrow_back:")
