"""Web UI for the research agent.  Run with:  streamlit run app.py"""
import hmac
import os
import threading
import traceback
from datetime import date

import streamlit as st

import agent

SAMPLE_QUESTIONS = [
    "Explain Spark Architecture",
    "What is Delta Lake",
    "Change Data Capture vs Change Data Feed",
]

# Demo limits, used only when the app runs on the owner's stored key. 0 = unlimited.
# Override in Streamlit secrets with SESSION_LIMIT and DAILY_LIMIT.
DEFAULT_SESSION_LIMIT = 5
DEFAULT_DAILY_LIMIT = 100

st.set_page_config(page_title="DE Research Agent", page_icon="🔎", layout="centered")


def secret(name: str, default=None):
    """Read a Streamlit secret (server side only). Returns default if it is not set."""
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource
def daily_counter() -> dict:
    """One counter shared by all visitors of this running app."""
    return {"day": date.today(), "count": 0, "lock": threading.Lock()}


def take_daily_slot(limit: int) -> bool:
    """Count one question against the daily cap. Returns False if the cap is used up."""
    c = daily_counter()
    with c["lock"]:
        if c["day"] != date.today():
            c["day"], c["count"] = date.today(), 0
        if limit > 0 and c["count"] >= limit:
            return False
        c["count"] += 1
        return True


# The owner's key lives in Streamlit secrets and is used only on the server.
# It is never put into a widget, so it is never sent to the visitor's browser.
server_key = secret("GROQ_API_KEY")
access_code = secret("APP_ACCESS_CODE")
session_limit = int(secret("SESSION_LIMIT", DEFAULT_SESSION_LIMIT))
daily_limit = int(secret("DAILY_LIMIT", DEFAULT_DAILY_LIMIT))

if "questions_used" not in st.session_state:
    st.session_state.questions_used = 0
if "result" not in st.session_state:
    st.session_state.result = None  # (report, path, stats) of the last run

with st.sidebar:
    st.header("Settings")
    if server_key:
        with st.expander("Use my own Groq key (optional)"):
            own_key = st.text_input("Groq API key", type="password", help="Free key from console.groq.com/keys")
    else:
        own_key = st.text_input("Groq API key", type="password", help="Free key from console.groq.com/keys")

    authorised = True
    if server_key and access_code and not own_key.strip():
        code_in = st.text_input("Access code", type="password")
        authorised = hmac.compare_digest(code_in.encode(), str(access_code).encode())

    simple = st.toggle(
        "Explain in simple language",
        value=False,
        help="Easy words and everyday examples, as if explaining to a child.",
    )

    with st.spinner("Indexing your documents..."):
        kb = agent.get_kb()
    st.caption(f"📚 {kb.docs} document(s) loaded")
    if kb.skipped:
        with st.expander(f"{len(kb.skipped)} file(s) skipped"):
            for s in kb.skipped:
                st.write(s)

# Decide which key to use for this visitor
if own_key.strip():
    api_key, limited = own_key.strip(), False
elif server_key and authorised:
    api_key, limited = str(server_key), True
else:
    api_key, limited = None, False

with st.sidebar:
    if limited and session_limit > 0:
        left = max(session_limit - st.session_state.questions_used, 0)
        st.caption(f"Demo questions left in this session: {left}")


def pick_sample(q: str) -> None:
    st.session_state.pending = q


# st.chat_input is the ChatGPT/Claude-style box: Enter or the arrow on the right sends it.
typed = st.chat_input("Ask a data engineering research question...")
question = (typed or st.session_state.pop("pending", None) or "").strip()

st.title("🔎 Data Engineering Research Agent")
st.caption("Searches the web and your documents, and writes a sourced report. Free to use.")

# Clickable sample questions, only shown before the first question
if not question and st.session_state.result is None:
    st.write("Try one of these:")
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for i, (col, q) in enumerate(zip(cols, SAMPLE_QUESTIONS)):
        col.button(q, key=f"sample_{i}", on_click=pick_sample, args=(q,), use_container_width=True)

if question:
    if api_key is None:
        if server_key and access_code:
            st.error("Please enter the access code in the sidebar first.")
        else:
            st.error("Enter your Groq API key in the sidebar first.")
        st.stop()

    if limited:
        if session_limit > 0 and st.session_state.questions_used >= session_limit:
            st.warning("You've reached the demo limit for this session. "
                       "Add your own free Groq key in the sidebar to keep going.")
            st.stop()
        if not take_daily_slot(daily_limit):
            st.warning("The demo has reached its daily limit. Please come back tomorrow, "
                       "or add your own free Groq key in the sidebar.")
            st.stop()
        st.session_state.questions_used += 1

    st.session_state.result = None
    steps: list[str] = []

    with st.chat_message("user"):
        st.write(question)

    with st.status("Agent is working...", expanded=True) as status:
        def show_step(text: str) -> None:
            steps.append(text)
            st.write(text)

        try:
            report, path, stats = agent.run_agent(question, api_key=api_key, on_step=show_step, simple=simple)
            status.update(label=f"Done in {stats['seconds']:.1f} s", state="complete", expanded=False)
            st.session_state.result = (report, path, stats)
        except agent.OffTopicError as e:
            status.update(label="Out of scope", state="complete", expanded=False)
            st.info(str(e))
        except Exception:
            # Technical details go to the server log only, never to the screen.
            traceback.print_exc()
            status.update(label="Something went wrong", state="error")
            st.error("Sorry, something went wrong. Please try again in a moment.")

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
