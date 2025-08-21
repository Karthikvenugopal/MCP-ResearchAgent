# Nexus — Autonomous Research Agent

> Zero-cost, production-ready research agent built on **LangGraph** +
> **Gemini 2.5 Flash** + **MCP tool servers**.  
> No paid APIs, no vector database, no LangSmith.

---

## Architecture

```
 ┌─────────────────────────────────────────────────────────────────────┐
 │                         NEXUS  v1.0                                 │
 │                                                                     │
 │   HTTP POST /research                                               │
 │   ────────────────────►  ┌────────────────────────────────────┐    │
 │                           │       FastAPI  (api/main.py)       │    │
 │   JSON ResearchResponse  │   • request-id middleware           │    │
 │   ◄────────────────────  │   • structlog JSON logging          │    │
 │                           │   • /health liveness probe          │    │
 │                           └──────────────┬─────────────────────┘    │
 │                                          │ ainvoke(state, config)   │
 │                           ┌──────────────▼─────────────────────┐    │
 │                           │      LangGraph StateGraph           │    │
 │                           │       (agent/graph.py)              │    │
 │                           │                                     │    │
 │                           │  ┌──────────────────────────────┐  │    │
 │                           │  │  START                        │  │    │
 │                           │  │    │                          │  │    │
 │                           │  │    ▼                          │  │    │
 │                           │  │  researcher ──tool_calls?──► tools│  │
 │                           │  │     ▲                    │   │  │    │
 │                           │  │     └────────────────────┘   │  │    │
 │                           │  │    │ (no more tool calls)     │  │    │
 │                           │  │    ▼                          │  │    │
 │                           │  │  synthesizer                  │  │    │
 │                           │  │    │                          │  │    │
 │                           │  │    ▼                          │  │    │
 │                           │  │   END                         │  │    │
 │                           │  └──────────────────────────────┘  │    │
 │                           │                                     │    │
 │                           │  SQLite checkpointer (session mem) │    │
 │                           └──────────────┬─────────────────────┘    │
 │                                          │                          │
 │                    ┌─────────────────────▼────────────────────┐    │
 │                    │               TOOL LAYER                  │    │
 │                    │                                           │    │
 │                    │  [Python tools – always available]        │    │
 │                    │   search_web    DuckDuckGo (no key)      │    │
 │                    │   fetch_url     httpx + retry             │    │
 │                    │   search_github GitHub REST API (public)  │    │
 │                    │                                           │    │
 │                    │  [MCP tools – if Node.js available]       │    │
 │                    │   filesystem    read/write research_data/ │    │
 │                    │   fetch         MCP-native URL fetch      │    │
 │                    └───────────────────────────────────────────┘    │
 │                                                                     │
 │  LLM: Gemini 2.5 Flash (Google AI Studio free tier)                │
 └─────────────────────────────────────────────────────────────────────┘
```

### Node descriptions

| Node | Role |
|------|------|
| **researcher** | Binds Gemini to all tools; runs ReAct loop — plans, calls tools, observes, iterates |
| **tools** | `ToolNode` executes one round of tool calls in parallel |
| **synthesizer** | Final LLM call with `with_structured_output(ResearchReport)` to produce the JSON report |

---

## Tech Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| Agent orchestration | LangGraph 0.2 | Free |
| LLM | Gemini 2.5 Flash (AI Studio) | Free tier |
| Web search | DuckDuckGo (langchain-community) | Free, no key |
| URL fetch | httpx / MCP fetch server | Free |
| GitHub search | GitHub REST API v3 (public) | 60 req/hr unauth |
| File I/O | MCP filesystem server | Free, local |
| Session memory | SQLite via SqliteSaver | Free, local |
| API layer | FastAPI + uvicorn | Free |
| Container | Docker | Free |

---

## Local Setup (without Docker)

### Prerequisites

- Python 3.11+
- Node.js 20+ (for MCP servers — optional but recommended)
- A free [Google AI Studio](https://aistudio.google.com/) API key

```bash
# 1. Create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. (Optional) Install MCP servers
npm install -g @modelcontextprotocol/server-filesystem \
               @modelcontextprotocol/server-fetch

# 4. Configure secrets
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your key>

# 5. Run the API server
uvicorn api.main:app --host 0.0.0.0 --port 8080 --reload
```

---

## Docker Setup (recommended)

```bash
# Build the image
docker build -t nexus .

# Run (only GOOGLE_API_KEY is required)
docker run \
  -e GOOGLE_API_KEY=your_key_here \
  -p 8080:8080 \
  --name nexus \
  nexus

# Optional: persist the SQLite DB and research files across restarts
docker run \
  -e GOOGLE_API_KEY=your_key_here \
  -p 8080:8080 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/research_data:/app/research_data \
  --name nexus \
  nexus
```

---

## API Reference

### `POST /research`

Submit a research query.

**Request body**

```json
{
  "query": "What are the latest breakthroughs in quantum error correction?",
  "session_id": "my-session-001",
  "max_iterations": 12
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `query` | string | Yes | — | Research question (3–2000 chars) |
| `session_id` | string | No | auto UUID | Reuse to keep memory across queries |
| `max_iterations` | int | No | 12 | Max LLM+tool iterations (3–30) |

**Response body**

```json
{
  "summary": "Quantum error correction saw significant advances in 2024-2025...",
  "key_findings": [
    "Google's Willow chip demonstrated below-threshold error rates in 2024",
    "Microsoft achieved a topological qubit milestone in early 2025",
    "IBM's error mitigation techniques reduced logical error rates by 40%"
  ],
  "sources": [
    "https://blog.google/technology/research/google-willow-quantum-chip/",
    "https://azure.microsoft.com/en-us/blog/microsoft-topological-qubit/",
    "https://research.ibm.com/blog/condor-error-mitigation"
  ],
  "confidence_score": 0.87,
  "session_id": "my-session-001",
  "tool_calls_made": 6,
  "processing_time_seconds": 28.4
}
```

### `GET /health`

Liveness / readiness probe.

```json
{
  "status": "ok",
  "version": "1.0.0",
  "tools_loaded": 5,
  "mcp_servers": ["filesystem", "fetch"]
}
```

---

## Sample Query & Expected Output

```bash
curl -s -X POST http://localhost:8080/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main differences between Tokio and async-std Rust runtimes in 2025?",
    "session_id": "rust-research-1"
  }' | jq .
```

Expected output format:

```json
{
  "summary": "Tokio remains the dominant async runtime in the Rust ecosystem...",
  "key_findings": [
    "Tokio 1.x has 85M+ monthly downloads vs async-std's ~2M",
    "Tokio uses a work-stealing scheduler; async-std uses a thread-per-core model",
    "Most major frameworks (Axum, Actix-web) default to Tokio",
    "async-std is compatible with the smol ecosystem and is more minimal",
    "Tokio offers richer tooling: tokio-console, tracing integration"
  ],
  "sources": [
    "https://tokio.rs",
    "https://github.com/tokio-rs/tokio",
    "https://github.com/async-rs/async-std",
    "https://www.arewewebyet.org/"
  ],
  "confidence_score": 0.82,
  "session_id": "rust-research-1",
  "tool_calls_made": 5,
  "processing_time_seconds": 31.7
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

Tests mock all HTTP calls and run entirely offline.

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | Yes | Google AI Studio key (free at aistudio.google.com) |
| `GITHUB_TOKEN` | No | GitHub PAT — raises rate limit from 60 → 5000 req/hr |
| `DB_PATH` | No | SQLite path (default: `/app/data/nexus.db`) |
| `MCP_CONFIG_PATH` | No | MCP config path (default: `config/mcp_config.json`) |

---

## Project Structure

```
.
├── agent/
│   ├── __init__.py
│   ├── graph.py          # LangGraph state machine (researcher → tools → synthesizer)
│   ├── tools.py          # MCP wrappers + Python-native tools + retry logic
│   └── prompts.py        # System prompt and few-shot research examples
├── api/
│   ├── __init__.py
│   ├── main.py           # FastAPI app, lifespan, /research, /health
│   └── models.py         # Pydantic request/response models
├── config/
│   └── mcp_config.json   # MCP server definitions (filesystem + fetch)
├── tests/
│   ├── __init__.py
│   └── test_tools.py     # Unit tests for all tool wrappers
├── .env.example
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Limitations & Known Constraints

- **DuckDuckGo rate limits**: heavy usage may trigger temporary blocks; the
  agent retries automatically.
- **GitHub unauthenticated**: 60 requests/hour. Set `GITHUB_TOKEN` to raise
  this to 5000/hr.
- **Gemini free tier**: 15 RPM / 1M TPD. For sustained load, add delays or
  upgrade.
- **MCP servers require Node.js**: the Python-native fallback tools activate
  automatically if Node.js is absent.
