# GAIA Benchmark Agent

**An autonomous, multi-modal LangGraph agent built for the GAIA Level-1 benchmark, featuring ephemeral in-memory `bm25s` session RAG, E2B Firecracker sandboxing, bespoke MediaWiki tooling, and a standalone FastMCP server.**

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-State_Machine-orange.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Inference_Providers-yellow.svg)
![E2B](https://img.shields.io/badge/E2B-Firecracker_Sandbox-purple.svg)
![FastMCP](https://img.shields.io/badge/FastMCP-MediaWiki_Server-teal.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> [!NOTE]
> Built for the **Hugging Face Agents Course (Unit 4: GAIA Benchmark)** using an open-weight model stack served via Hugging Face Inference Providers.

## Overview

GAIA tasks demand multi-step web research, historical point-in-time verification, multi-modal file parsing (PDF, Office documents, spreadsheets, audio, images, ZIP archives), and deterministic computation, all evaluated under a strict exact-match scoring contract.

This agent runs a 4-node **LangGraph** state machine that stages task attachments, reasons over a focused 12-tool surface with ephemeral per-task document indexing, executes Python inside isolated sandboxes, and emits strictly formatted answers through a 3-tier constrained formatter.

```mermaid
flowchart TD
    START(("START")) --> FileDL["file_downloader_node (Stages attachment or reports unavailable)"]
    FileDL --> Processor["processor_node (Qwen3-32B + 12 bound tools)"]
    Processor -->|"tool_calls"| Tools["tools (LangGraph ToolNode)"]
    Tools --> Processor
    Processor -->|"done"| Formatter["formatter_node (3-tier emit_final_answer cascade)"]
    Formatter --> END(("END"))
```

For a full technical breakdown of state flow, chunking mechanics, sandbox isolation, and design trade-offs, see **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

## Key Engineering Highlights

- **Ephemeral In-Memory `bm25s` Session RAG**: Long fetched documents (`> 4,000` chars) (Wikipedia articles, web pages, PDFs, transcripts) are chunked with structure awareness (preserving Markdown headings, tables, and `.navbox` blocks) and indexed in RAM per task. Tools return a compact **Document Receipt** (metadata, TOC, opening excerpt) while the solver queries deep sections via `search_session_docs`. Tabular files (`.csv`, `.xlsx`) bypass text chunking to preserve row/column alignment, and every `SessionDocStore` is cleared in `finally:` for strict per-task isolation.
- **E2B Firecracker Sandbox + Hardened Fallback**: `python_eval` runs Python inside isolated `e2b-code-interpreter` Firecracker microVMs with automatic upload of local task files (`file_paths`), 30s timeouts, and 8,000-char output caps. When `E2B_API_KEY` is unset (and `fallback_to_local: true`), it falls back cleanly to a timeout-bounded local subprocess with guaranteed temporary file cleanup.
- **Disciplined 12-Tool Surface**: Consolidates file parsing behind a unified `read_file` dispatcher (PDF, DOCX, PPTX with tables & speaker notes, text/code, CSV, multi-sheet Excel, Zip-Slip-hardened ZIP extraction, and audio transcription) alongside bespoke MediaWiki tools (`wikipedia_page_fetch` with `.navbox` preservation and `wikipedia_page_as_of` for exact `oldid` historical snapshots) and lazy multimodal inference.
- **Two-Stage Reasoning & 3-Tier Constrained Formatter**: Decouples free-form reasoning (`processor_node`) from strict exact-match output (`formatter_node`), cascading from `tool_choice="emit_final_answer"` to a bounded plain-text retry (`<= 200` chars) and a deterministic `FINAL ANSWER:` regex fallback without ever leaking raw reasoning.
- **Standalone FastMCP MediaWiki Server**: `gaia/mcp_wiki_server.py` exposes `wikipedia_page_fetch` and `wikipedia_page_as_of` over both `stdio` and `streamable-http` MCP transports for reuse in external MCP clients.
- **Streaming Gradio UI & Isolated Offline Evaluation**: `app.py` streams row-by-row progress updates to keep HF Spaces WebSockets alive, while `eval/run_local_eval.py` provides an isolated offline GAIA Level-1 evaluation harness outside the runtime package.

## Model Stack (Spring 2025)

All models run via Hugging Face Inference Providers (`provider: "auto"`) with lazy client initialization, keeping local container footprint lean for CPU-only Spaces:

| Role | Model ID | Used By |
| :--- | :--- | :--- |
| **Reasoning, Tool Calling & Formatting** | `Qwen/Qwen3-32B` | `processor_node`, `formatter_node` |
| **Vision-Language QA** | `Qwen/Qwen2.5-VL-72B-Instruct` | `analyze_image` |
| **Speech-to-Text (ASR)** | `openai/whisper-large-v3` | `read_file` (audio attachments) |

All model IDs, sampling parameters (`repetition_penalty: 1.0`, `thinking_enabled: false`), RAG thresholds, and sandbox settings are configurable in [`config.yaml`](config.yaml).

## Tooling Surface (12 Tools)

| Tool | Category | Purpose |
| :--- | :--- | :--- |
| `tavily_web_search` | Web Search | High-precision web search via `tavily-python` |
| `duck_web_search` | Web Search | Fallback web search via DuckDuckGo (`ddgs`) |
| `wiki_search` | Wikipedia | Search Wikipedia article titles and summaries |
| `wikipedia_page_fetch` | Wikipedia | Full article extraction preserving `.navbox` templates (auto-indexed if `> 4k` chars) |
| `wikipedia_page_as_of` | Wikipedia | Historical MediaWiki `oldid` snapshot as of a specific ISO date (auto-indexed if `> 4k` chars) |
| `arxiv_search` | Research | Search and retrieve arXiv paper metadata and abstracts |
| `fetch_webpage` | Web Extraction | Clean main-content extraction via `trafilatura` (auto-indexed if `> 4k` chars) |
| `youtube_transcript` | Media | Fetch YouTube captions/transcripts (auto-indexed if `> 4k` chars) |
| `read_file` | Files & Audio | Unified dispatcher for PDF, DOCX, PPTX, TXT/code/JSON, CSV, multi-sheet XLSX, ZIP, and audio transcription |
| `analyze_image` | Vision | Targeted visual QA over local image attachments via `Qwen2.5-VL-72B-Instruct` |
| `python_eval` | Computation | Sandboxed Python execution (E2B Firecracker microVM or hardened local fallback) with optional `file_paths` staging |
| `search_session_docs` | Session RAG | BM25 lexical search over long documents indexed during the current task |

## Quickstart & Environment Variables

Requires **Python 3.13+** (see `.python-version`).

```bash
git clone <repo_url>
cd gaia
uv sync                            # core runtime + dev dependencies
# Optional: include `datasets` for the offline GAIA evaluation harness:
# uv sync --extra eval
# Or install core runtime with pip:
# pip install -r requirements.txt

cp .env.example .env
```

Configure the following keys in `.env` (or as Hugging Face Space Secrets):

| Variable | Requirement | Description |
| :--- | :--- | :--- |
| `HF_INFERENCE_KEY` | **Required** | Hugging Face token with **"Make calls to Inference Providers"** permission (`HF_TOKEN` is also accepted as fallback). |
| `TAVILY_API_KEY` | **Required** (for Tavily) | API key for `tavily_web_search`. |
| `E2B_API_KEY` | **Recommended** | API key for E2B Firecracker microVM execution in `python_eval`. When unset, falls back to a hardened local subprocess if `sandbox.fallback_to_local: true` in `config.yaml`. |

## Usage

### 1. Gradio App (Hugging Face Space Entry Point)

```bash
python app.py
```

Sign in with your Hugging Face account via the UI and click **"Run Evaluation & Submit All Answers"** to fetch the live Unit 4 question set, stream per-task progress, and submit predictions to the scoring API.

### 2. Offline GAIA Level-1 Evaluation Harness

Install the optional `eval` dependency (`uv sync --extra eval` or `pip install ".[eval]"`) and run:

```bash
python -m eval.run_local_eval
```

The harness downloads `gaia-benchmark/GAIA` (`2023_level1`, `validation`) into gitignored `.eval_cache/`, stages only raw attachment files into a temporary directory for the agent, scores predictions with official GAIA exact-match normalization, and writes JSON + Markdown reports to `.eval_cache/`. Supports `--limit N`, `--task-ids ...`, and live Unit 4 question-ID intersection.

### 3. Standalone FastMCP MediaWiki Server

Expose `wikipedia_page_fetch` and `wikipedia_page_as_of` to any MCP-compatible client:

```bash
# Default stdio transport (Claude Desktop, Cursor, local MCP clients)
python -m gaia.mcp_wiki_server

# Networked Streamable HTTP transport
python -m gaia.mcp_wiki_server --transport streamable-http --host 127.0.0.1 --port 8000
```

### 4. Unit Tests

```bash
pytest
```

All unit tests run offline with mocked network/model/sandbox calls — verifying `SessionDocStore` chunking & isolation, `python_eval` E2B/local execution, multi-sheet Excel & Zip Slip defenses, MediaWiki parsing, `formatter_node` 3-tier fallback, and FastMCP tool registration.

## Project Structure

```text
.
├── app.py                              # Streaming Gradio UI (HF Space entry point)
├── config.yaml                         # Centralized model, RAG, sandbox & graph config
├── .env.example                        # Documented environment variable template
├── pyproject.toml / requirements.txt   # Synchronized Python 3.13 manifests
├── docs/
│   └── ARCHITECTURE.md                 # Full technical architecture & diagrams
├── eval/
│   └── run_local_eval.py               # Isolated offline GAIA L1 evaluation CLI
├── gaia/
│   ├── agent.py                        # Lazy 4-node LangGraph builder & 3-tier formatter
│   ├── states.py                       # AgentState TypedDict
│   ├── session_rag.py                  # Ephemeral in-memory bm25s SessionDocStore
│   ├── mcp_wiki_server.py              # Standalone FastMCP MediaWiki server
│   ├── utils.py                        # Config loader, HF token helper, downloader, answer parser
│   ├── prompts/
│   │   ├── prompt.yaml                 # Domain-general solver system prompt
│   │   └── vlm_prompt.yaml             # Vision-language analysis prompt
│   └── tools/
│       ├── __init__.py                 # 12-tool registry (ALL_TOOLS / get_tools)
│       ├── basic.py                    # python_eval (E2B + hardened local fallback)
│       ├── web.py                      # Search, MediaWiki (oldid + .navbox), arXiv, web, YouTube
│       ├── files.py                    # PDF, DOCX, PPTX, text, CSV, XLSX, Zip-Slip-safe ZIP
│       ├── media.py                    # Lazy analyze_image (VLM) & transcribe_audio (ASR)
│       ├── dispatcher.py               # Unified read_file router + tabular bypass
│       └── rag.py                      # search_session_docs tool
└── tests/                              # Offline unit test suite (pytest)
```

## Scope & Known Limitations

- **Upstream HF Scoring API File Endpoint (`huggingface/agents-course#624`)**: The hosted Unit 4 scoring Space (`GET /files/{task_id}`) intermittently returns HTTP `404` for tasks with attached files. When this occurs, `file_downloader_node` injects a clear `[FILE UNAVAILABLE]` signal after bounded retries so the agent responds with `unknown` rather than looping or fabricating. To evaluate all file-bearing tasks end-to-end, use `python -m eval.run_local_eval`.
- **Visual Video Frame Counting**: `youtube_transcript` handles spoken narration and captions cleanly, while fine-grained visual counting across silent video frames is outside the scope of a transcript + single-image VLM stack.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
