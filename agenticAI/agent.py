"""
Data Engineering Research Agent: a minimal agentic AI (Groq free tier version).

An agent is just a LOOP:
    1. Send the conversation + a list of tools to the LLM
    2. If the LLM asks to call a tool -> run it, add the result to the conversation, go to 1
    3. If the LLM answers in plain text -> it is done

Important lesson: don't trust the model to report what it did, or to obey limits.
This program records which pages were really read, enforces the limits in code,
and saves the report itself.

Use it from the terminal:   python agent.py "Kafka vs Pulsar"
Use it from the web UI:     streamlit run app.py
"""
import json
import os
import re
import sys
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from groq import Groq

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")  # change if Groq retires it
MAX_STEPS = 10     # safety limit so the agent can never loop forever
MAX_SEARCHES = 3   # limits enforced in code, not just asked for in the prompt
MAX_READS = 3
REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")

SYSTEM_PROMPT = """You are a research assistant for data engineers, focused on
data streaming and data pipelines (Kafka, Flink, Spark, Delta Lake, Debezium, etc).
Work like this: do at most 3 different searches, read 2-3 of the most relevant pages
with read_page, then write a short report with: Summary, Key points, Trade-offs.
Rules:
- Only state facts that appear in pages you actually read with read_page.
  Search snippets alone are not enough. If something is unverified, say so.
- Never repeat a search. If a search gives nothing new, read a page instead.
- Do NOT write a sources list and do NOT claim to have saved any file.
  The program adds the real sources and saves the report itself."""

# What the program (not the model) knows really happened. Reset for every run.
READ_URLS: list[str] = []
SEEN_QUERIES: set[str] = set()


def reset_state() -> None:
    READ_URLS.clear()
    SEEN_QUERIES.clear()


# ---------- TOOLS: plain Python functions the LLM may call ----------

def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets for the top results."""
    key = " ".join(query.lower().split())
    if key in SEEN_QUERIES:
        return "You already ran this exact search. Use read_page on a promising URL instead."
    if len(SEEN_QUERIES) >= MAX_SEARCHES:
        return "Search limit reached. Use read_page on a URL you already found, then write the report."
    SEEN_QUERIES.add(key)
    results = DDGS().text(query, max_results=5)
    return "\n".join(f"- {r['title']}\n  {r['href']}\n  {r['body']}" for r in results) or "No results."


def read_page(url: str) -> str:
    """Download a web page and return its readable text (first 4000 characters)."""
    if url not in READ_URLS and len(READ_URLS) >= MAX_READS:
        return "Page read limit reached. Write the final report from the pages you already read."
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ").split())[:4000]
        if url not in READ_URLS:
            READ_URLS.append(url)  # only recorded when the read really worked
        return text
    except Exception as e:
        return f"Could not read page: {e}"


TOOLS = {f.__name__: f for f in (web_search, read_page)}


# Groq needs each tool described to the model in JSON.
def _tool(fn, params: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": fn.__doc__,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOL_SCHEMAS = [
    _tool(web_search, {"query": "What to search for"}),
    _tool(read_page, {"url": "Full URL of the page to read"}),
]


# ---------- Finishing: done by code, not by the model ----------
def build_report(question: str, answer: str) -> str:
    sources = "\n".join(f"- {u}" for u in READ_URLS) or "- (no pages were read, treat claims as unverified)"
    return f"# {question}\n\n{answer}\n\n## Sources (pages actually read)\n{sources}\n"


def save_report(question: str, report: str) -> str:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:50] or "report"
    path = os.path.join(REPORTS_DIR, f"{datetime.now():%Y%m%d_%H%M}_{slug}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    return path


# ---------- THE AGENT LOOP ----------
def run_agent(question: str, api_key: str | None = None, on_step=print):
    """Run the agent. Calls on_step(text) for each action. Returns (report, saved_path)."""
    reset_state()
    client = Groq(api_key=api_key or os.environ["GROQ_API_KEY"])
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_STEPS + 1):
        last_step = step == MAX_STEPS
        if last_step:  # out of budget: forbid tools so the model must write its answer
            messages.append({"role": "user", "content":
                "You are out of steps. Write the final report now from what you have found. Do not call tools."})
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS,
            tool_choice="none" if last_step else "auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:  # no tool requested -> final answer
            report = build_report(question, msg.content or "")
            return report, save_report(question, report)

        # remember what the model asked for
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls
            ],
        })

        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                on_step(f"[step {step}] {call.function.name}({', '.join(str(v) for v in args.values())})")
                output = TOOLS[call.function.name](**args)
            except Exception as e:  # feed errors back so the agent can recover
                output = f"Tool error: {e}"
            # the observation goes back to the model
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(output)})

    raise RuntimeError("Agent stopped without producing a final answer.")


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "Kafka vs Pulsar for streaming ingestion"
    report_text, path = run_agent(topic)
    print("\n=== FINAL ANSWER ===\n" + report_text)
    print(f"Saved to: {path}")
