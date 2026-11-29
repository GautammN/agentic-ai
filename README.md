# Data Engineering Research Agent

A small agentic AI that researches **data engineering** questions (streaming, pipelines, CDC, table formats and more). It searches the web, reads pages, searches your own PDF notes, and writes a short report with the sources it actually used.

Built to learn how agents work: the agent loop is written by hand in about 100 lines, with no agent framework hiding it. Everything runs on free tools.

**Live demo:** https://agentic-ai-gn.streamlit.app/

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentic-ai-gn.streamlit.app/)

![App screenshot](docs/screenshot.png)

## Features

- **Agent loop with tools:** the model decides when to search the web, read a page, or search your documents, then writes the report.
- **Your own knowledge base:** drop text-based PDFs into a folder; they are indexed locally with BM25 keyword ranking and used together with the web.
- **Honest sources:** the code, not the model, records which web pages were read and which PDF pages were retrieved, and lists them in the report.
- **Limits enforced in code:** a step budget, plus caps on searches and page reads.
- **Guardrails:** refuses questions outside data engineering, never reveals its instructions or technical details, and treats web and PDF text as untrusted.
- **Streamlit web UI:** chat-style input, clickable sample questions, live progress, downloadable report, response time and token usage.
- **Free:** uses the Groq free tier and DuckDuckGo search. No paid services.

## How it works

```
question
   |
   v
topic check (is it about data engineering?) --no--> polite refusal
   |yes
   v
+----------------------- agent loop (max 12 steps) -----------------------+
|  model decides --> search_knowledge | web_search | read_page            |
|        ^                          |                                     |
|        +------ tool result -------+                                     |
+--------------------------------------------------------------+---------+
                                                               |
                                                               v
                      answer check --> report + real sources --> saved to reports/
```

1. A first quick model call decides whether the question is about data engineering.
2. The agent loop sends the conversation and tool list to the model. If the model asks for a tool, the code runs it and sends back the result. This repeats until the model writes its answer.
3. The answer is checked for leaked internals, then the code adds the sources and saves the report.

## Requirements

- Python 3.10 or newer
- A free Groq API key from https://console.groq.com/keys

## Quick start

### Windows (PowerShell)

```powershell
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
git clone <your-repo-url>
cd <repo-folder>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501), paste your Groq key into the sidebar, and ask a question or click a sample.

Each time you open a new terminal, activate the virtual environment first. The prompt should start with `(.venv)`.

> A virtual environment cannot be moved. If you move the project folder, delete `.venv` and create it again.

### Terminal version

```powershell
$env:GROQ_API_KEY="your-key"      # macOS/Linux: export GROQ_API_KEY="your-key"
python agent.py "Flink vs Spark Structured Streaming"
```

## Using your own PDFs

1. Put text-based PDFs in the `knowledge/` folder (it is created on first start).
2. Start the app. The sidebar shows how many documents were loaded and lists any that were skipped.
3. Ask a question. The report's Sources section lists the PDF files and pages that were retrieved.

Notes:
- Scanned PDFs (images of pages) have no text and are skipped. They would need OCR.
- The index is cached in `knowledge/.index_cache.json`. New or changed PDFs are re-read automatically.
- The few passages that match a question are sent to the model provider. Don't use confidential documents.

## Deploying to Streamlit Community Cloud

1. Push the project to a GitHub repository (do not commit `knowledge/`, `.venv/` or any secrets).
2. On https://share.streamlit.io choose the repo, branch `main` and main file `app.py`. Under *Advanced settings* pick Python 3.12.
3. Open the app's **Secrets** and add:
   ```toml
   GROQ_API_KEY = "your-key"        # used only on the server, never shown to visitors
   SESSION_LIMIT = 5                # questions per visitor session (0 = unlimited)
   DAILY_LIMIT = 100                # questions per day across all visitors (0 = unlimited)
   APP_ACCESS_CODE = "choose-one"   # optional: visitors must enter this code to use your key
   ```
4. Visitors can use the app without a key. They can also paste their own free Groq key in the sidebar, which has no demo limits.

The stored key is read with `st.secrets` and is never placed in a page widget, so it is not sent to visitors' browsers. The limits protect your free quota from being used up by strangers.

To run locally with a stored key, put the same lines in `.streamlit/secrets.toml` (already in `.gitignore`).

> If you deploy a public app, don't ship documents you don't have the right to share: the app shows passages from the files in `knowledge/`.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Groq API key | Streamlit secret `GROQ_API_KEY`, or typed in the sidebar | none |
| Demo limits | Streamlit secrets `SESSION_LIMIT`, `DAILY_LIMIT` | 5 per session, 100 per day |
| Access code | Streamlit secret `APP_ACCESS_CODE` | none (off) |
| Model | `GROQ_MODEL` environment variable | `openai/gpt-oss-120b` |
| Agent limits | Constants at the top of `agent.py` | 12 steps, 3 web searches, 3 page reads, 3 document searches |

Free-tier model names change over time. If you get a "model not found" error, set `GROQ_MODEL` to a current model that supports tool use (see the Groq docs for the list).

## Project structure

```
agent.py          tools, agent loop, guardrails, usage tracking
knowledge.py      PDF reading, chunking, BM25 search
app.py            Streamlit web UI
requirements.txt  dependencies
knowledge/        your PDFs (not committed)
reports/          generated reports (not committed)
```

## Known limitations

- Keyword search (BM25) can miss paraphrases. Embeddings would improve recall.
- The topic check is done by a model, so borderline questions can be misjudged.
- Web pages are cut at 4000 characters, so some claims may rest on partial reading.
- "Passages retrieved" in the Sources section means the text was given to the model, not that every passage was used.
- Search comes from DuckDuckGo through the `ddgs` package and can occasionally return nothing. Retry in that case.

## Ideas for next steps

- Embeddings for better document search
- More tools (arXiv, GitHub search)
- A self-check step that flags unsupported claims in the draft
- A list of past reports in the sidebar

## Security

- Never commit API keys. The app takes the key from the sidebar or an environment variable.
- `.gitignore` excludes `.venv/`, `.env`, `reports/` and `knowledge/`.
- If a key is ever pasted somewhere public, revoke it in the Groq console and create a new one.

## License

Add a license of your choice (for example MIT) before sharing the code publicly.
