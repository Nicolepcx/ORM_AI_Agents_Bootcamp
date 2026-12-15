import streamlit as st

from core import system_map as sm
from core import ui

st.caption("O'REILLY LIVE EVENT")
st.title("AI Agents Bootcamp · Lab")
st.markdown(
    "**Designing and deploying enterprise agentic systems.** This is the lab for the hands-on parts of both days. "
    "Every page follows the same path: **read** what the piece does, **run** it against a real model, "
    "**change** one thing and compare, then **check yourself**. A few steps ask you to write a line or two of code; "
    "every one of them comes with hints in stages, so you never get stuck."
)

left, right = st.columns(2, gap="large")
for col, day in zip((left, right), (1, 2)):
    title, sub = sm.DAY_TITLES[day]
    with col, st.container(border=True):
        st.markdown(f"### Day {day} · {title}")
        st.caption(sub)
        ui.page_link(f"views/day{day}_overview.py", label=f"Day {day} overview: how it fits together", icon=":material/map:")
        for c in (c for c in sm.COMPONENTS.values() if c.day == day):
            for path, label in c.labs:
                done = len(ui.progress_of(path.split("/")[-1].removesuffix(".py")))
                ui.page_link(path, label=label + (f"  ·  {done} step{'s' if done != 1 else ''} run" if done else ""),
                             icon=":material/check_circle:" if done else ":material/radio_button_unchecked:")

st.markdown("#### The system you are building across both days")
st.markdown(
    "One request travels through a properly engineered agent system. "
    "Blue blocks are **Day 1** (building the agent), green blocks are **Day 2** (making it production-grade)."
)
sm.show_map()
st.caption(
    "The lab runs on a shared model budget and nothing you type is stored. "
    "The notebooks on GitHub and in Colab are the take-home version of every page."
)
