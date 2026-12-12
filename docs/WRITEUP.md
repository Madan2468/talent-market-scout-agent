# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph & State Design

The agent is modeled as an explicit LangGraph `StateGraph` over a single typed `ScoutState` (`TypedDict`), separating **deterministic data processing** from **LLM reasoning**:

- **`intake_request` -> `assess_clarity`:** Loads user preferences (e.g., currency, work mode) from a persistent LangGraph `Store` (`PersistentMemoryStore`) keyed by `user_id`, applies remembered defaults when omitted, and runs a structured clarity check (`ClarificationAssessment`).
- **Conditional Edge #1 (`route_after_clarity`):** Routes ambiguous requests (e.g., *"Engineer, Texas"*) to `clarify_with_user`; clear requests (e.g., *"Data Analyst, Bangalore"*) proceed directly to `plan_search`.
- **`plan_search` -> `approve_plan` (optional HITL #2) -> `fetch_postings`:** Drafts a structured `SearchPlan`, optionally pauses for user approval/editing, and binds `@tool` jobs API wrappers (`search_adzuna_jobs` and `search_public_jobs`) to the model. Tool outputs write full `JobPosting` objects into a context-local `FetchRunBuffer` while returning lightweight summaries to the model, keeping tool-calling context compact even at 250+ postings.
- **Conditional Edge #2 (`route_after_fetch`) + `broaden_search`:** Deduplicates postings and checks against `min_postings_threshold`. If insufficient and `search_retries < 2`, `broaden_search` widens the date window, expands title variants, and broadens location before looping back—capped strictly at 2 retries.
- **Parallel Batch Analysis via `Send()`:** `route_after_fetch` chunks postings into batches of `BATCH_SIZE` (default 40) and fans out parallel `Send("analyze_batch", ...)` workers, reducing `BatchAnalysisResult` items via `operator.add`. `merge_analysis` then computes exact counts, recency, top employers, annualized salary median/IQR, and canonicalized skills deterministically before `write_brief` renders the Pydantic `MarketBrief` (JSON + Markdown).

**Why this structure?** Keeping math, deduplication, currency/period normalization, and confidence threshold enforcement in Python (`normalization.py`) guarantees every number in the final brief traces back to real postings and eliminates LLM arithmetic hallucinations.

---

## 2. Human-in-the-Loop (HITL) Design

The graph implements two explicit `interrupt()` checkpoints backed by LangGraph's `MemorySaver`:

1. **`clarify_with_user` (Minimum Bar):** Triggered only when `is_clear == False` and `clarification_rounds == 0`. It calls `interrupt({"type": "clarification", "questions": ...})` (1–3 targeted questions) and halts execution. When the CLI or FastAPI `/api/runs/{thread_id}/resume` endpoint passes `Command(resume=...)`, LangGraph restores the exact checkpointed `ScoutState` on that `thread_id`, parses the answers via `ClarificationAnswerResolution` (gracefully handling even vague user replies by documenting explicit assumptions instead of re-looping), and updates the `Store` if the user expressed currency or work-mode preferences.
2. **`approve_plan` (Recommended):** Triggered after `plan_search` (unless `auto_approve_plan=True`). It calls `interrupt({"type": "plan_approval", "search_plan": ...})`, allowing the CSM to approve or edit `title_variants`, `location`, `date_range_days`, and `target_postings` before API calls execute.

---

## 3. Failure Modes (Honest Assessment)

- **Ambiguous salary strings & missing pay periods:** Job boards frequently omit whether a salary is hourly, monthly, or annual, or embed ranges inside HTML descriptions. Our magnitude heuristic (`infer_salary_period`) handles common USD/EUR/GBP/INR patterns (including Indian `LPA`), but unusual stipends or high daily contractor rates can still be misclassified.
- **Adzuna location string sensitivity & regional coverage:** Adzuna matches city names differently across countries (e.g., `"Bengaluru"` vs `"Bangalore"`), and zero-key fallback APIs skew heavily toward tech/remote roles. Niche non-tech roles in small towns may still return thin samples after 2 broadening retries—surfaced honestly via `Low` confidence tags and `RunNotes.warnings`.
- **LLM structured output & batch relevance drift:** On large batches, an LLM can occasionally misclassify an adjacent role as relevant or emit malformed JSON. We mitigate this with `.with_retry()`, optional `.with_fallbacks()`, and deterministic keyword extraction / fallback brief generation, though deterministic fallback extraction is narrower than semantic LLM extraction.
- **Single-process checkpointing:** `MemorySaver` keeps paused thread state in RAM; restarting the FastAPI server drops in-flight paused threads (whereas `PersistentMemoryStore` persists user preferences to disk).

---

## 4. What's Next

1. **Durable Postgres Checkpointer & Store:** Replace `MemorySaver` and JSON-backed `InMemoryStore` with `PostgresSaver` and `PostgresStore` so paused HITL threads survive container restarts and horizontal scaling.
2. **Live FX & Semantic Deduplication:** Pull daily FX rates instead of the static FX table, and add embedding similarity clustering to catch cross-board reposts with slightly reworded titles/company names (e.g., staffing agency reposts).
3. **Streaming Progress & Evaluation Suite:** Stream node-by-node progress via Server-Sent Events (SSE) into the Web UI and build a golden evaluation dataset measuring skill-extraction F1 and clarity-routing accuracy across diverse roles.
