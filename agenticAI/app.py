"""Web UI for the research agent.  Run with:  streamlit run app.py"""
import os
import traceback

import streamlit as st

import agent

SAMPLE_QUESTIONS = [
    "Explain Spark Architecture",
    "Cache vs Persist in Spark",
    "Change Data Capture vs Change Data Feed",
]

st.set_page_config(page_title="DE Research Agent", page_icon="🔎", layout="centered")

# --- Sidebar: API key stays in the browser session, never in code or files ---
with st.sidebar:
    st.header("Settings")
    key_input = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Free key from console.groq.com/keys",
    )
    with st.spinner("Indexing your documents..."):
        kb = agent.get_kb()
    st.caption(f"📚 {kb.docs} document(s) loaded")
    if kb.skipped:
        with st.expander(f"{len(kb.skipped)} file(s) skipped"):
            for s in kb.skipped:
                st.write(s)

if "result" not in st.session_state:
    st.session_state.result = None  # (report, path) of the last run


def pick_sample(q: str) -> None:
    st.session_state.pending = q


# st.chat_input is the ChatGPT/Claude-style box: Enter or the arrow on the right sends it.
typed = st.chat_input("Ask a data engineering research question...")
question = (typed or st.session_state.pop("pending", None) or "").strip()

st.title("🔎 Data Engineering Research Agent")
st.caption("Searches the web, reads pages, and writes a sourced report. Free Groq API.")

# Clickable sample questions, only shown before the first question
if not question and st.session_state.result is None:
    st.write("Try one of these:")
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for i, (col, q) in enumerate(zip(cols, SAMPLE_QUESTIONS)):
        col.button(q, key=f"sample_{i}", on_click=pick_sample, args=(q,), use_container_width=True)

if question:
    if not key_input.strip():
        st.error("Enter your Groq API key in the sidebar first.")
        st.stop()

    st.session_state.result = None
    steps: list[str] = []

    with st.chat_message("user"):
        st.write(question)

    with st.status("Agent is working...", expanded=True) as status:
        def show_step(text: str) -> None:
            steps.append(text)
            st.write(text)

        try:
            report, path, stats = agent.run_agent(question, api_key=key_input.strip(), on_step=show_step)
            status.update(label=f"Done in {stats['seconds']:.1f} s", state="complete", expanded=False)
            st.session_state.result = (report, path, stats)
        except agent.OffTopicError as e:
            status.update(label="Out of scope", state="complete", expanded=False)
            st.info(str(e))
        except Exception:
            # Technical details go to the developer's terminal only, never to the screen.
            traceback.print_exc()
            status.update(label="Something went wrong", state="error")
            st.error("Sorry, something went wrong. Please check your API key and try again in a moment.")

# Show the last result (kept in session so the download button doesn't wipe it)
if st.session_state.result:
    report, path, stats = st.session_state.result
    st.markdown(report)
    st.download_button(
        "Download report (.md)",
        data=report,
        file_name=os.path.basename(path),
        mime="text/markdown",
    )
    st.caption(f"⏱ {agent.format_stats(stats)}")
    st.caption(f"Also saved as {os.path.basename(path)} in the reports folder.")
