# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: open demand, normalized compensation bands, canonicalized skills, hiring outlook, and full run notes.

---

## What It Does

1. **Intakes a hiring request** (`role`, `location`, plus optional `seniority`, `work_mode`, `currency`, and `user_id`) into a typed `ScoutState` and loads cross-run preferences (e.g., preferred currency) from a LangGraph `Store`.
2. **Assesses clarity & pauses when ambiguous (HITL #1):** Uses `interrupt()` to ask 1–3 targeted questions (e.g., `"Engineer, Texas"` -> specialty & city vs statewide), then resumes on the same thread via `Command(resume=...)`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip this pause automatically.
3. **Plans the search & requests approval (HITL #2):** Drafts a `SearchPlan` (title variants, location, country code, date range, target postings) and pauses via `interrupt()` so the user can approve or edit parameters before hitting external job APIs (can be skipped with `--auto-approve-plan` or the UI toggle).
4. **Fetches & deduplicates real job postings via tool calling:** Binds LangChain `@tool` functions (`search_adzuna_jobs` primary + `search_public_jobs` zero-key fallback across Remotive and Arbeitnow) to the chat model, deduplicates postings, and broadens the search **at most twice** if volume is below threshold.
5. **Analyses postings in parallel via LangGraph `Send()`:** Splits postings into configurable batches (`BATCH_SIZE=40`) and fans out parallel `analyze_batch` workers so large result sets (`>200` postings) stay safely within context limits.
6. **Computes deterministic metrics & writes a grounded brief:** Normalizes mixed currencies and pay periods (`hourly`/`daily`/`monthly`/`annual`/INR `LPA`) into a single annual currency, computes exact median & IQR (25th–75th percentile), merges skill spelling variants (e.g., `Postgres` -> `PostgreSQL`), enforces confidence thresholds, and produces **JSON + Markdown** via Pydantic `with_structured_output` with retries and model fallback.

---

## Architecture

![Talent Market Scout Architecture Flowchart](docs/architecture.svg)

```mermaid
flowchart TD
    START(["START"]) --> intake["intake_request — Load/Save Store Preferences"]
    intake --> clarity["assess_clarity — Structured LLM Check"]
    clarity -->|ambiguous| clarify["clarify_with_user — HITL Pause #1: interrupt()"]
    clarity -->|clear| plan["plan_search — Draft SearchPlan"]
    clarify -->|"Command(resume=...)"| plan
    plan -->|interactive| approve["approve_plan — HITL Pause #2: interrupt()"]
    plan -->|auto_approve_plan| fetch["fetch_postings — Model Tool Calling + Dedupe"]
    approve -->|"Command(resume=...)"| fetch
    fetch -->|"too few & retries < 2"| broaden["broaden_search — Max 2 Retries"]
    broaden --> fetch
    fetch -->|"enough or retries=2: Send() fan-out"| batch["analyze_batch x N — Parallel Skill & Relevance Extraction"]
    fetch -->|"0 postings"| merge["merge_analysis — Deterministic Metrics & Salary Normalization"]
    batch --> merge
    merge --> brief["write_brief — Structured Pydantic Brief + Confidence Guardrails"]
    brief --> ENDNode(["END"])
```

### Text / ASCII Flow (Raw Editor View)

```text
START
  │
  ▼
[intake_request]  (Loads/saves user currency & work_mode in LangGraph Store)
  │
  ▼
[assess_clarity]
  ├── ambiguous ──▶ [clarify_with_user] (HITL Pause #1: interrupt() + Command(resume=...))
  │                        │
  └── clear ───────────────┴──▶ [plan_search]
                                      │
                                      ├── interactive ──▶ [approve_plan] (HITL Pause #2: interrupt())
                                      │                         │
                                      └── auto_approve ─────────┴──▶ [fetch_postings] (@tool + dedupe)
                                                                           │
                                        ┌── too few & retries < 2 ─────────┤
                                        ▼                                  ├── enough / retries == 2
                                 [broaden_search] (max 2 retries)          │   (Send() parallel fan-out)
                                        │                                  ▼
                                        └─────────────────────────▶ [analyze_batch x N] (or 0 -> merge)
                                                                           │
                                                                           ▼
                                                                    [merge_analysis] (Python math + IQR)
                                                                           │
                                                                           ▼
                                                                     [write_brief] (JSON + Markdown)
                                                                           │
                                                                           ▼
                                                                          END
```

### Confidence Tag Thresholds

| Dimension | High | Medium | Low | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Demand & Volume / Skills / Market Dynamics** | `>= 25` relevant postings | `8–24` relevant postings | `< 8` relevant postings | 25+ unique postings provides stable employer & skill distributions; `< 8` is directional only. |
| **Compensation** | `>= 15` pay-disclosing postings | `5–14` pay-disclosing postings | `< 5` pay-disclosing postings | Pay disclosure rates vary widely by region; median/IQR requires enough disclosed samples, not just total ads. |

A post-generation guardrail in `write_brief` clamps every insight's `posting_count` to verified sample bounds and enforces these thresholds deterministically.

---

## Project Structure

```text
src/talent_scout/
├── config.py          # Pydantic settings, LLM provider setup, retry + fallback wrappers
├── models.py          # Typed Pydantic schemas (HiringRequest, SearchPlan, JobPosting, MarketBrief)
├── state.py           # LangGraph ScoutState & BatchWorkerInput TypedDicts
├── prompts.py         # Centralized system prompts for each node
├── normalization.py   # Salary period/FX normalization, dedupe, skill aliases, metrics & confidence rules
├── store.py           # PersistentMemoryStore (LangGraph Store with JSON persistence)
├── graph.py           # Explicit LangGraph StateGraph with interrupt(), Command, Send(), MemorySaver
├── web.py             # FastAPI backend + REST endpoints for HITL pause/resume
├── cli.py             # Typer + Rich interactive CLI & uvicorn server launcher
├── static/
│   └── index.html     # Minimal web UI supporting both HITL pauses, JSON/Markdown tabs, downloads
└── tools/
    └── jobs_api.py    # @tool search_adzuna_jobs & search_public_jobs (Remotive, Arbeitnow)
tests/                 # Unit, edge-case, HITL, Send(), Store, and FastAPI endpoint tests
scripts/
└── generate_samples.py # Generates live sample runs into samples/
docs/
└── WRITEUP.md         # 1-page architecture, HITL, failure modes, and roadmap write-up
```

---

## Setup & Running Locally

### 1. Install dependencies

Requires **Python 3.11+** (`uv` recommended):

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add at least one LLM API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GOOGLE_API_KEY`) plus optional free Adzuna keys (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com)):

```bash
cp .env.example .env
```

> **Note:** If Adzuna credentials are omitted, the agent automatically falls back to `search_public_jobs` (Remotive, Arbeitnow) using legitimate public JSON APIs without scraping.

### 3. Run the Web UI (Recommended)

```bash
talent-scout serve --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 4. Run via Interactive CLI

```bash
# Clear request (skips clarification pause; pauses for optional plan approval unless --auto-approve-plan)
talent-scout run --role "Data Analyst" --location "Bangalore" --currency INR --auto-approve-plan --out-json brief.json --out-md brief.md

# Ambiguous request (triggers clarifying questions + plan approval)
talent-scout run --role "Engineer" --location "Texas" --user-id csm_alex
```

### 5. Run Tests

```bash
pytest -v
```

### 6. Generate Live Sample Runs

Once `.env` is configured with your API keys:

```bash
python scripts/generate_samples.py
```

### 7. Docker Deployment

```bash
docker build -t talent-market-scout .
docker run -p 8000:8000 --env-file .env talent-market-scout
```

---

## Known Limitations

- **Static FX conversion table:** Cross-currency normalization uses a static USD FX table in `normalization.py` rather than live daily FX quotes.
- **Heuristic salary period detection:** When job APIs return numeric pay without an explicit period, `infer_salary_period` uses magnitude thresholds (with currency-aware rules for INR), which can misclassify extreme edge cases (e.g., part-time stipends vs high daily contractor rates).
- **In-memory checkpointing (`MemorySaver`):** Paused threads survive across `Command(resume=...)` within a running process, while cross-restart user preferences persist via `PersistentMemoryStore` (`.scout_store.json`). Production multi-worker deployments should swap `MemorySaver` for `PostgresSaver`.
- **Fallback API coverage:** Zero-key public APIs (Remotive, Arbeitnow) skew toward tech/remote/EU roles; non-tech local markets perform best with Adzuna credentials configured.
