"""
Data Engineering Research Agent: a minimal agentic AI (Groq free tier version).

An agent is just a LOOP:
    1. Send the conversation + a list of tools to the LLM
    2. If the LLM asks to call a tool -> run it, add the result to the conversation, go to 1
    3. If the LLM answers in plain text -> it is done

Setup (all free):
    pip install -r requirements.txt
    Get a free key at https://console.groq.com/keys
    PowerShell:  $env:GROQ_API_KEY="your-key"
    python agent.py "Kafka vs Pulsar for streaming ingestion"
"""
import json
import os
import sys
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from groq import Groq

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")  # change if Groq retires it
MAX_STEPS = 10 # safety limit so the agent can never loop forever

SYSTEM_PROMPT = """You are a research assistant for data engineers, focused on
data streaming (Kafka, Flink, Spark Structured Streaming, Pulsar, Kinesis, Debezium, etc).
Work like this: do at most 2 searches, read at most 3 pages, then write a short
report with: Summary, Key points, Trade-offs, and Sources (URLs).
Only state facts you found in the pages. Finally call save_report with the report,
then reply with the report text."""


# ---------- TOOLS: plain Python functions the LLM may call ----------

def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets for the top results."""
    results = DDGS().text(query, max_results=5)
    return "\n".join(f"- {r['title']}\n  {r['href']}\n  {r['body']}" for r in results) or "No results."


def read_page(url: str) -> str:
    """Download a web page and return its readable text (first 4000 characters)."""
    try:
        html = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"}).text
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return " ".join(soup.get_text(" ").split())[:4000]
    except Exception as e:
        return f"Could not read page: {e}"


def save_report(filename: str, content: str) -> str:
    """Save the final markdown report to a file in the 'reports' folder."""
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", os.path.basename(filename))
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved to {path}"


TOOLS = {f.__name__: f for f in (web_search, read_page, save_report)}


# Unlike Gemini's SDK, Groq needs each tool described to the model in JSON.
# This description is what the LLM reads to decide when and how to call a tool.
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
    _tool(save_report, {"filename": "File name ending in .md", "content": "Full markdown report"}),
]


# ---------- THE AGENT LOOP ----------
def run_agent(question: str) -> None:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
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
            print("\n=== FINAL ANSWER ===\n" + (msg.content or ""))
            return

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
                print(f"[step {step}] tool: {call.function.name}({args})")
                output = TOOLS[call.function.name](**args)
            except Exception as e:  # feed errors back so the agent can recover
                output = f"Tool error: {e}"
            # the observation goes back to the model
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(output)})

    print("Stopped: reached MAX_STEPS without a final answer.")


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "Kafka vs Pulsar for streaming ingestion"
    run_agent(topic)
