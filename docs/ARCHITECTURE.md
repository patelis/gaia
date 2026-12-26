# GAIA Benchmark Agent — Technical Architecture

This document describes the architecture, runtime lifecycle, tool design, and operational trade-offs of the **GAIA Benchmark Agent** — an autonomous multi-modal agent built with LangGraph, ephemeral in-memory `bm25s` session retrieval, E2B Firecracker sandboxing, and a standalone FastMCP MediaWiki server.

---

## 1. System Overview & Design Principles

The [GAIA (General AI Assistants)](https://huggingface.co/datasets/gaia-benchmark/GAIA) benchmark tests real-world assistant capabilities across multi-hop web research, historical fact verification, Office document and spreadsheet analysis, audio/image comprehension, and deterministic code execution — scored via strict exact-match normalization.

This system is engineered around six first-principles constraints:

1. **Stateless Per-Task Execution**: Every task starts from a clean slate, retrieving evidence solely from live web/API queries and attached task files with no shared cross-task state.
2. **Bounded Context via Ephemeral Session RAG**: Long web pages, Wikipedia revisions, PDFs, and transcripts are indexed in RAM per task using `bm25s` rather than truncated blindly or stuffed into the LLM context window.
3. **Isolated Code Execution**: Deterministic computation, data parsing, and multi-step verification run inside E2B Firecracker microVMs with automatic local file staging and a hardened local subprocess fallback.
4. **Disciplined 12-Tool Surface**: Overlapping single-purpose tools are consolidated behind clean interfaces (`read_file`, `python_eval`, `search_session_docs`) while preserving bespoke tools where generic wrappers lose fidelity (MediaWiki `oldid` revisions and `.navbox` extraction).
5. **Two-Stage Reasoning & Formatting**: Open-ended tool reasoning (`processor_node`) is decoupled from strict GAIA output formatting (`formatter_node`), enforced through a 3-tier constrained emission cascade.
6. **CPU-Only Hugging Face Spaces Readiness**: All heavy model inference runs remotely through Hugging Face Inference Providers with lazy client initialization, keeping local container memory under ~550 MB with fast cold starts on free 2-vCPU Spaces.

---

## 2. LangGraph 4-Node State Machine

The runtime graph in `gaia/agent.py` is constructed lazily via `build_agent(config_path=None, local_files_dir=None)` so importing the package performs zero network calls or model initialization.

```mermaid
flowchart TD
    START(("START")) --> FileDL["file_downloader_node (Stages attachment or reports unavailable)"]
    FileDL --> Processor["processor_node (Qwen3-32B + 12 bound tools)"]
    Processor -->|"tool_calls present"| Tools["tools (LangGraph ToolNode)"]
    Tools --> Processor
    Processor -->|"no tool_calls"| Formatter["formatter_node (3-tier emit_final_answer cascade)"]
    Formatter --> END(("END"))
```

### State Schema (`gaia/states.py`)

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    task_id: str
    file_name: str
    file_path: str
    file_error: str
    final_answer: str
```

### Node Responsibilities

| Node | Responsibility | Key Safeguards |
| :--- | :--- | :--- |
| **`file_downloader_node`** | Checks if `file_name` is set; downloads from `{api.base_url}/files/{task_id}` into `data/task_files/{task_id}/` (or stages from `local_files_dir` in offline evaluation). | Bounded exponential retry/backoff; on unrecoverable HTTP errors (e.g., `404`), populates `file_error` and injects a `[FILE UNAVAILABLE]` `HumanMessage` so the solver does not loop or fabricate. |
| **`processor_node`** | Invokes `Qwen/Qwen3-32B` with the system prompt (`gaia/prompts/prompt.yaml`) and all 12 bound tools. | Controlled by `graph.recursion_limit` (default `30` in `config.yaml`). Supports `thinking_enabled: false` via `/no_think` and strips `<think>...</think>` tags when thinking is enabled. |
| **`tools`** | Standard LangGraph `ToolNode` executing tool calls and injecting `RunnableConfig` (`InjectedToolArg`) for session-scoped tools. | Uniform string return contract across all 12 tools; bounded outputs or automatic routing into `SessionDocStore`. |
| **`formatter_node`** | Converts the solver's final reasoning trace into a strict GAIA-compliant exact-match string in `final_answer`. | 3-tier constrained cascade (`emit_final_answer` tool call -> bounded plain-text retry -> regex fallback) with consistent `/no_think` handling. |

---

## 3. Ephemeral In-Memory `bm25s` Session RAG

Long Wikipedia articles (30k–80k characters), academic PDFs, web pages, and YouTube transcripts routinely exceed the effective attention budget of a 32B reasoning model when combined with multi-turn tool outputs. Blindly truncating at 8k–16k characters silently discards evidence located deeper in the document (such as discography tables, appendices, or `.navbox` listings).

To solve this without external databases or cross-task state bleed, `gaia/session_rag.py` implements an ephemeral, task-scoped in-memory `SessionDocStore` backed by `bm25s`.

```mermaid
sequenceDiagram
    participant App as BasicAgent.__call__
    participant Store as SessionDocStore (in-memory bm25s)
    participant Tool as Web / File Tool
    participant LLM as processor_node (Qwen3-32B)

    App->>Store: Instantiate fresh SessionDocStore(threshold=4000, chunk=700, overlap=100)
    App->>LLM: Invoke graph with config["configurable"]["session_store"] = store
    LLM->>Tool: Call wikipedia_page_fetch / fetch_webpage / read_file / youtube_transcript
    Tool->>Store: maybe_ingest_document(text, source, config, title)
    alt len(text) <= 4,000 chars
        Store-->>Tool: Return full text inline
    else len(text) > 4,000 chars
        Store->>Store: Structure-aware chunking (headings, tables, .navbox) + bm25s index
        Store-->>Tool: Return Document Receipt (~1,500 chars: doc_id, TOC, opening excerpt)
    end
    Tool-->>LLM: Return inline text or Document Receipt
    LLM->>Store: search_session_docs(query, doc_id, top_k=5)
    Store-->>LLM: Top-k chunks with [doc_id#chunk_idx | Heading] headers
    App->>Store: finally: store.clear()
```

### Core Mechanics

- **Ingestion Threshold (`> 4,000` chars)**: Short documents pass through verbatim to avoid unnecessary tool turns. Documents exceeding `session_rag.threshold_chars` (`4,000` by default) are chunked and indexed in memory.
- **Structure-Aware Chunking**: Chunks target `chunk_size: 700` characters with `chunk_overlap: 100` while respecting document structure — preserving Markdown headings (`#`, `##`, `###`), Markdown/pipe tables (avoiding mid-row splits whenever possible), and MediaWiki `.navbox` blocks, attaching the active section heading to each chunk.
- **Document Receipt Protocol**: Upon indexing, `SessionDocStore.ingest()` returns a compact receipt (~1,500 chars max) containing:
  - Assigned `doc_id`, source identifier, and title
  - Total character length and chunk count
  - Extracted Table of Contents (section headings)
  - Opening excerpt
  - Explicit prompt to query deeper sections via `search_session_docs(query=..., doc_id=...)`
- **Tabular Exclusion Rule**: Spreadsheets (`.xlsx`, `.xls`) and `.csv` files intentionally **bypass** `SessionDocStore` and return structured tabular previews directly (capped at `16,000` chars). Chunking tabular rows as prose destroys column alignment and breaks aggregations; when full computation is required, the agent passes the file path directly to `python_eval`.
- **Per-Task Isolation & Teardown**: `BasicAgent.__call__` instantiates a fresh `SessionDocStore` per question, threads it through LangGraph's `RunnableConfig["configurable"]["session_store"]`, and invokes `store.clear()` inside a `finally:` block. No state persists across tasks or hits disk.
- **Fallback Behavior**: If a tool is invoked outside an active session store (e.g., standalone unit tests), `maybe_ingest_document()` cleanly caps output at `fallback_max_chars` (`16,000`) with a `[Truncated ...]` notice.

### Why Lexical In-Memory `bm25s` Fits CPU-Only HF Spaces

| Dimension | In-Memory `bm25s` | Local Dense Embedding Index | External Managed Vector DB |
| :--- | :--- | :--- | :--- |
| **Index Latency (50k-char page)** | ~10–20 ms on 2 vCPU | ~3–6 s on CPU | Network round-trip + upsert overhead |
| **Container RAM Footprint** | ~350–550 MB total | ~2.0–2.8 GB (PyTorch + weights) | Low local RAM, external service state |
| **Cold Start (HF Spaces)** | ~3–6 s | ~20–35 s | Secret & connection overhead |
| **Entity / Exact-Token Precision** | High (dates, names, catalog IDs, tables) | Can dilute rare proper nouns | Depends on hybrid config |
| **Per-Task Isolation** | Trivial (`store.clear()` per task) | Trivial | Requires per-task namespace hygiene |

---

## 4. Sandboxed Python Execution (`python_eval`)

Deterministic arithmetic, date manipulation, string/cipher transforms, statistical aggregations, and multi-sheet Excel analysis are handled by `python_eval(code: str, file_paths: list[str] | None = None)` in `gaia/tools/basic.py`.

- **Primary Backend — E2B Firecracker MicroVMs (`sandbox.backend: "e2b"`)**:
  - Lazily imports `e2b_code_interpreter.Sandbox` when `E2B_API_KEY` is configured.
  - Uploads any local files passed via `file_paths` into the microVM so scripts can open them using either their basename or local path.
  - Enforces `timeout_seconds` (`30s`), captures stdout, stderr, and execution results/exceptions, caps combined output to `max_output_chars` (`8,000`), and closes the sandbox in `finally:`.
- **Hardened Local Subprocess Fallback**:
  - Triggered when `sandbox.backend == "local"`, or when `E2B_API_KEY` is unset and `sandbox.fallback_to_local: true`.
  - Executes code in an isolated child process using `sys.executable`, writes temporary scripts inside a `try/finally` cleanup block, enforces `timeout_seconds`, and applies the same `8,000`-character output cap.
  - When `sandbox.fallback_to_local: false` and `E2B_API_KEY` is missing, fails closed with an explicit error directing the operator to configure `E2B_API_KEY`.

---

## 5. Disciplined 12-Tool Surface

All bound tools are registered centrally in `gaia/tools/__init__.py` (`ALL_TOOLS` / `get_tools()`). Keeping the tool surface compact minimizes schema token overhead and reduces tool-selection ambiguity for 32B-class models.

```mermaid
flowchart LR
    Agent["processor_node (Qwen3-32B)"]

    subgraph Web["Web, Knowledge & Media (8)"]
        T1["tavily_web_search"]
        T2["duck_web_search"]
        T3["wiki_search"]
        T4["wikipedia_page_fetch"]
        T5["wikipedia_page_as_of"]
        T6["arxiv_search"]
        T7["fetch_webpage"]
        T8["youtube_transcript"]
    end

    subgraph Files["Files & Multimodal (2)"]
        T9["read_file"]
        T10["analyze_image"]
    end

    subgraph Compute["Computation (1)"]
        T11["python_eval"]
    end

    subgraph SessionRAG["Session RAG (1)"]
        T12["search_session_docs"]
    end

    Agent --> Web
    Agent --> Files
    Agent --> Compute
    Agent --> SessionRAG
```

### Unified File Dispatcher (`gaia/tools/dispatcher.py` + `gaia/tools/files.py`)

Rather than binding separate tools for every file format, a single `@tool def read_file(file_path, sheet_name=None)` dispatches to plain Python readers by extension:

| Extensions | Internal Handler | Session RAG Policy | Notable Behavior |
| :--- | :--- | :--- | :--- |
| `.pdf` | `read_pdf` (`pypdf`) | Routed through `maybe_ingest_document` | Page-delimited text extraction |
| `.docx` | `read_docx` (`python-docx`) | Routed through `maybe_ingest_document` | Paragraphs and tables |
| `.pptx` | `read_pptx` (`python-pptx`) | Routed through `maybe_ingest_document` | Slide text, tables, and speaker notes |
| `.txt`, `.md`, `.py`, `.json`, `.jsonld`, `.yaml`, `.yml`, `.xml`, `.html`, `.log` | `read_text_file` | Routed through `maybe_ingest_document` | UTF-8 text decoding |
| `.csv` | `read_csv` (`polars`) | **Bypassed** (tabular direct return) | Schema + rows without duplicating small tables (`<= 50` rows) |
| `.xlsx`, `.xls` | `read_excel` (`openpyxl` / `polars`) | **Bypassed** (tabular direct return) | Lists all sheet names, defaults to first sheet, supports explicit `sheet_name` |
| `.zip` | `extract_zip` (`zipfile`) | Returns extracted file manifest | Zip Slip path-traversal protection (`os.path.commonpath` check) |
| `.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a` | `transcribe_audio` (`whisper-large-v3`) | Routed through `maybe_ingest_document` | Remote ASR via lazy `InferenceClient` |
| `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp` | Guidance message | N/A | Directs the solver to call `analyze_image(image_path, question)` |

### Bespoke MediaWiki Tooling (`gaia/tools/web.py`)

Standard search snippets and summary APIs frequently drop structured Wikipedia tables, navigation boxes, and historical revisions. Two dedicated tools close that gap:

- **`wikipedia_page_fetch`**: Retrieves full article content and explicitly extracts `.navbox` templates via BeautifulSoup so structured chronologies, rosters, and linked lists remain searchable inside `SessionDocStore`.
- **`wikipedia_page_as_of`**: Queries the MediaWiki Revision API to resolve the latest revision `oldid` on or before a requested ISO date, then fetches that exact historical snapshot — eliminating temporal drift on questions anchored to a past year or month.

Both tools delegate to plain, `RunnableConfig`-free helpers (`_wikipedia_page_fetch_raw` and `_wikipedia_page_as_of_raw`) so the standalone FastMCP server shares the identical extraction logic.

### Lazy Multimodal Inference (`gaia/tools/media.py`)

`InferenceClient` instances are created lazily on first invocation using `provider="auto"` and `get_hf_token()` (`HF_INFERENCE_KEY`, falling back to `HF_TOKEN`):

- **`analyze_image(image_path, question)`**: Encodes local images and invokes `Qwen/Qwen2.5-VL-72B-Instruct` guided by `gaia/prompts/vlm_prompt.yaml` for targeted visual inspection (diagrams, charts, board states, screenshots).
- **`transcribe_audio(audio_path)`**: Invokes `openai/whisper-large-v3` via HF Inference Providers, invoked automatically whenever `read_file` encounters an audio extension.

---

## 6. Two-Stage Reasoning & 3-Tier Constrained Formatter

GAIA scoring normalizes answers and requires exact matches without conversational framing (e.g., `42` rather than `The answer is 42.`). Combining free-form chain-of-thought with strict output formatting inside a single LLM call degrades either reasoning depth or format compliance.

`gaia/agent.py` separates these concerns into two sequential stages:

1. **Stage 1 — `processor_node`**: Runs `Qwen/Qwen3-32B` (`temperature: 0.6`, `repetition_penalty: 1.0` per the Qwen3 model card, `max_new_tokens: 4096`, `timeout: 300s`) with all 12 tools bound until the model stops issuing tool calls.
2. **Stage 2 — `formatter_node`**: Receives the original question and the solver's trace, applies `/no_think` consistently when `thinking_enabled: false`, and executes a 3-tier extraction cascade:
   - **Tier 1 (Constrained Tool Call)**: Calls `Qwen3-32B` with `tool_choice="emit_final_answer"` bound to a single Pydantic schema `emit_final_answer(answer: str)`.
   - **Tier 2 (Bounded Plain-Text Retry)**: If Tier 1 does not return a valid tool call (for example due to upstream provider quirkiness), retries with a concise plain-text extraction prompt capped at `<= 200` characters.
   - **Tier 3 (Deterministic Regex Fallback)**: Runs `extract_final_answer()` to parse an explicit `FINAL ANSWER:` marker, stripping markdown bolding and surrounding quotes. If no marker is present, `extract_final_answer()` returns `""` (never leaking raw chain-of-thought), and `BasicAgent` emits `"unknown"`.

---

## 7. Standalone FastMCP MediaWiki Server

`gaia/mcp_wiki_server.py` exposes the repository's bespoke MediaWiki capabilities (`wikipedia_page_fetch` and `wikipedia_page_as_of`) as a standalone [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server built on `mcp.server.fastmcp.FastMCP` (`mcp>=1.8.0`, supporting the `2025-03-26` specification).

- **Dual Transports**:
  - `--transport stdio` (default): For local MCP clients (Claude Desktop, Cursor, IDE agents, CLI test harnesses).
  - `--transport streamable-http --host 127.0.0.1 --port 8000`: For networked HTTP/SSE agent clients.
- **In-Process vs. MCP Boundary**: The LangGraph agent invokes the shared Python helpers in-process to keep HF Spaces latency and memory minimal, while `gaia/mcp_wiki_server.py` makes the exact same historical-revision and `.navbox` tools reusable across external MCP-compatible ecosystems.

---

## 8. Model Stack & Runtime Configuration

### Spring 2025 Open-Weight Model Stack

The model stack is anchored to the **Hugging Face Agents Course Unit 4** (Spring 2025) era using open-weight models served via Hugging Face Inference Providers, paired with actively maintained Python 3.13 / PyPI releases:

| Role | Model / Standard | Release Era | Provider / Runtime |
| :--- | :--- | :--- | :--- |
| **Reasoning & Formatting LLM** | `Qwen/Qwen3-32B` | April 2025 | HF Inference Providers (`provider: "auto"`) |
| **Vision-Language Model (VLM)** | `Qwen/Qwen2.5-VL-72B-Instruct` | January 2025 | HF Inference Providers (`provider: "auto"`) |
| **Speech-to-Text (ASR)** | `openai/whisper-large-v3` | Open-weight standard | HF Inference Providers (`provider: "auto"`) |
| **Code Sandbox** | E2B Code Interpreter | Firecracker microVMs | `e2b-code-interpreter>=1.0.0` (+ local fallback) |
| **Tool Interop Protocol** | MCP `2025-03-26` (FastMCP) | March 2025 | `mcp>=1.8.0` (`stdio` & `streamable-http`) |

### Centralized Configuration (`config.yaml`)

All tunable parameters live in `config.yaml` and are loaded via CWD-independent `load_config()` in `gaia/utils.py`:

- `models.llm` / `models.vlm` / `models.asr`: Model IDs, provider routing, temperature, repetition penalty, thinking toggle, timeouts, and token caps.
- `session_rag`: `threshold_chars` (`4000`), `chunk_size` (`700`), `chunk_overlap` (`100`), `default_top_k` (`5`), `fallback_max_chars` (`16000`).
- `sandbox`: `backend` (`"e2b"`), `fallback_to_local` (`true`), `timeout_seconds` (`30`), `max_output_chars` (`8000`).
- `graph`: `recursion_limit` (`30`).
- `api`: `base_url` (`https://agents-course-unit4-scoring.hf.space`), `files_dir` (`./data/task_files`).

---

## 9. Execution Harnesses

### Streaming Gradio HF Spaces UI (`app.py`)

- Implements the Hugging Face Spaces evaluation workflow (`gr.Blocks`, `gr.LoginButton`, `GET /questions`, `POST /submit`).
- `run_and_submit_all` is implemented as a **streaming generator (`yield status, results_df`)** that pushes incremental row updates after every completed question, preventing HF Spaces WebSocket timeouts during full 20-question runs.
- `BasicAgent` lazily builds the graph on first call and guarantees per-task `SessionDocStore` creation and teardown.

### Isolated Offline Evaluation Harness (`eval/run_local_eval.py`)

- Lives strictly outside the `gaia/` package so runtime modules have zero dependency on benchmark datasets or reference answers.
- Downloads `gaia-benchmark/GAIA` (`2023_level1`, `validation`) into a gitignored `.eval_cache/` directory via the optional `eval` extra (`datasets>=3.0.0`).
- Stages **only raw attachment files** (never ground-truth answers) into a temporary directory passed to `BasicAgent(local_files_dir=...)`.
- Supports intersecting with the live 20-task Unit 4 question IDs, running specific `--task-ids`, capping runs with `--limit N`, or evaluating the full 53-task Level-1 validation split.
- Computes official GAIA normalized exact-match accuracy (handling numeric normalization, punctuation/whitespace stripping, and comma-separated lists) and exports timestamped JSON and Markdown reports to `.eval_cache/`.

---

## 10. Known Limitations

1. **Upstream HF Scoring API File Endpoint (`huggingface/agents-course#624`)**: The hosted Unit 4 scoring Space (`GET /files/{task_id}`) has an upstream issue where file-bearing tasks return HTTP `404`. `file_downloader_node` handles this gracefully by surfacing `[FILE UNAVAILABLE]` so the agent returns `unknown` instead of looping or guessing. Full end-to-end verification across all file-bearing tasks is supported via `eval/run_local_eval.py`.
2. **Visual Video Frame Analysis**: Spoken content in YouTube videos is handled reliably via `youtube_transcript` (and indexed via `SessionDocStore` when long). Tasks requiring dense visual frame-by-frame object counting across silent video segments are outside the scope of a transcript + single-image VLM open-weight stack without dedicated video frame sampling.
