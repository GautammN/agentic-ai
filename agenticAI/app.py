"""Web UI for the research agent.  Run with:  streamlit run app.py"""
import os

import streamlit as st

import agent

st.set_page_config(page_title="DE Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 Data Engineering Research Agent")
st.caption("Searches the web, reads pages, and writes a sourced report. Free Groq API.")

# --- Sidebar: API key stays in the browser session, never in code or files ---
with st.sidebar:
    st.header("Settings")
    key_input = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Free key from console.groq.com/keys",
    )
    model = st.text_input("Model", value=agent.MODEL)
    st.markdown(
        f"**Limits:** {agent.MAX_SEARCHES} searches, {agent.MAX_READS} page reads, "
        f"{agent.MAX_STEPS} steps."
    )

question = st.text_input(
    "Research question",
    placeholder="e.g. Flink vs Spark Structured Streaming for exactly-once processing",
)
run = st.button("Research", type="primary", disabled=not question.strip())

if run:
    if not key_input.strip():
        st.error("Enter your Groq API key in the sidebar first.")
        st.stop()

    agent.MODEL = model.strip() or agent.MODEL
    steps: list[str] = []

    with st.status("Agent is working...", expanded=True) as status:
        def show_step(text: str) -> None:
            steps.append(text)
            st.write(text)

        try:
            report, path = agent.run_agent(question.strip(), api_key=key_input.strip(), on_step=show_step)
            status.update(label=f"Done in {len(steps)} tool calls", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Failed", state="error")
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

    st.markdown(report)
    st.download_button(
        "Download report (.md)",
        data=report,
        file_name=os.path.basename(path),
        mime="text/markdown",
    )
    st.caption(f"Also saved on disk: {path}")
