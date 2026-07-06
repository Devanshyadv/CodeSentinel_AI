# CodeSentinel

A production-grade multi-agent AI system that autonomously reviews GitHub repositories, detects bugs, generates fixes, writes tests, and opens pull requests — all without human intervention.

Built as a final-year CS capstone using LangGraph, Ollama, and a hybrid FAISS+BM25 retrieval stack.

---

## Architecture

The system is a 6-node LangGraph pipeline where each node is a specialized AI agent:

```
START
  └─► Planner          — ranks files by risk, builds a task graph
        └─► Code Analyzer   — detects bugs via AST + LLM reasoning
              └─► Fix Generator  — proposes patched code with unified diffs
                    └─► Test Writer    — generates pytest tests for each fix
                          └─► Critic        — scores fixes on correctness/safety/style
                                │  (score < threshold → retry Fix Generator, up to 3×)
                                └─► PR Creator    — opens a GitHub pull request
                                      └─► END
```

**Key design choices:**
- Critic drives a retry loop — low-confidence fixes are regenerated, not discarded
- Hybrid retrieval (FAISS dense + BM25 sparse, fused via Reciprocal Rank Fusion) gives the analyzer relevant context without hallucinating file contents
- Tree-sitter AST parsing extracts function/class structure before the LLM sees any code
- Fully local by default — runs on Ollama with no external API calls required

---

## Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph + LangChain |
| LLM | Ollama (`llama3.2`) — OpenAI optional fallback |
| Embeddings | `all-MiniLM-L6-v2` via SentenceTransformers |
| Retrieval | FAISS (dense) + BM25 (sparse) + RRF fusion |
| AST parsing | tree-sitter (Python + JavaScript) |
| GitHub | PyGithub + GitPython |
| API | FastAPI (port 8000) |
| UI | Streamlit (port 8501) |
| Config | Pydantic Settings + `.env` |

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running locally
- A GitHub personal access token (for PR creation)

---

## Setup

**1. Clone and install dependencies**

```bash
git clone https://github.com/your-username/codesentinel.git
cd codesentinel
pip install -r requirements.txt
```

**2. Pull the LLM**

```bash
ollama pull llama3.2
```

**3. Configure environment**

```bash
cp .env.example .env
# Edit .env — at minimum set GITHUB_TOKEN
```

Key variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `GITHUB_TOKEN` | *(required for PR creation)* | PAT with `repo` + `pull_requests` scopes |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `llama3.2` | Ollama model tag |
| `CONFIDENCE_THRESHOLD` | `0.70` | Minimum critic score to accept a fix |
| `MAX_RETRIES` | `3` | Max fix-regeneration attempts |
| `MAX_FILES_TO_REVIEW` | `5` | Files the planner selects per run |

---

## Usage

### CLI

```bash
# Analyze a GitHub repository
python main.py analyze --repo https://github.com/owner/repo

# JSON output
python main.py analyze --repo https://github.com/owner/repo --output json

# Build retrieval index for a local repo
python main.py index --repo-path /path/to/repo

# Run evaluation benchmarks
python main.py eval
```

### API server

```bash
uvicorn codesentinel.api.main:app --port 8000 --reload
```

Endpoints:

| Method | Path | Description |
|---|---|---|
| `POST` | `/analyze` | Submit a repo URL, returns `job_id` |
| `GET` | `/status/{job_id}` | Poll job status + current agent |
| `GET` | `/results/{job_id}` | Fetch full pipeline results |

### Streamlit UI

```bash
streamlit run codesentinel/ui/app.py
```

Opens at `http://localhost:8501` with six tabs:

- **Agent Trace** — step-by-step execution timeline with per-agent timing
- **Bugs Found** — detected bugs table with severity badges
- **Fixes** — side-by-side diff viewer per proposed fix
- **Tests** — generated test code with pass/fail indicators
- **Critic Scores** — radar chart (correctness / safety / style / test quality)
- **PR** — direct link to the opened pull request

### Makefile shortcuts

```bash
make install      # pip install -r requirements.txt
make run-api      # start FastAPI on :8000
make run-ui       # start Streamlit on :8501
make test         # pytest tests/
make eval         # run benchmark evaluation
make pull-model   # ollama pull llama3.2
make lint         # ruff check .
```

---

## Docker

Run the full stack (Ollama + API + UI) with Docker Compose:

```bash
docker compose up -d
```

Services started:

| Service | Port | Description |
|---|---|---|
| `ollama` | 11434 | Local LLM server |
| `app` | 8000 | FastAPI backend |
| `app` | 8501 | Streamlit UI |

The `app` container waits for Ollama's health check before starting.

---

## Tests

```bash
pytest tests/ -v
```

55 tests covering agents, graph state, and retrieval pipeline. All pass with no live LLM required — agents are tested against mocked outputs.

```
tests/test_agents.py      — per-agent unit tests
tests/test_graph.py       — end-to-end graph flow
tests/test_retrieval.py   — FAISS + BM25 + hybrid retriever
```

---

## Evaluation

The benchmark dataset (`codesentinel/evaluation/benchmarks/sample_buggy_repo/`) contains three Python files with 7 intentional bugs across severities:

| Bug | File | Type | Severity |
|---|---|---|---|
| Off-by-one in range | `calculator.py:18` | logic | medium |
| Division by zero | `calculator.py:30` | exception handling | high |
| Addition instead of multiply | `calculator.py:54` | logic | high |
| Unclosed file handle | `data_loader.py:27` | resource leak | medium |
| None dereference | `data_loader.py:45` | null deref | high |
| MD5 password hashing | `auth.py:24` | security | critical |
| Timing-attack vulnerable compare | `auth.py:35` | security | critical |

Run the evaluator against this benchmark:

```bash
python main.py eval
# or
make eval
```

Outputs precision, recall, F1, fix rate, and per-agent timing.

---

## Project structure

```
codesentinel/
├── agents/          # One module per LangGraph node
│   ├── planner.py
│   ├── code_analyzer.py
│   ├── fix_generator.py
│   ├── test_writer.py
│   ├── critic.py
│   └── (pr_creator lives in tools/)
├── graph/           # LangGraph builder, state schema, checkpointer
├── retrieval/       # FAISS indexer, BM25, hybrid retriever (RRF)
├── tools/           # GitHub PR tool, AST parser
├── api/             # FastAPI app (main.py + routes.py)
├── ui/              # Streamlit dashboard
├── evaluation/      # Metrics + benchmark runner
│   └── benchmarks/sample_buggy_repo/
├── prompts/         # Prompt templates per agent
└── config.py        # Pydantic Settings singleton
```
