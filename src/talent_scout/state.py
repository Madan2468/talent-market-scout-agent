"""Typed LangGraph state definitions for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

from talent_scout.models import (
    BatchAnalysisResult,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    SearchPlan,
)


def _merge_unique_str(existing: list[str], incoming: list[str]) -> list[str]:
    """Reducer that appends unique non-empty strings while preserving order."""
    seen = set(existing)
    merged = list(existing)
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


class ScoutState(TypedDict, total=False):
    """Explicit typed graph state shared across all Talent Market Scout nodes.

    Every field has a single clear responsibility:
    - Input & user identity: request, user_id, auto_approve_plan, min_postings_threshold, batch_size
    - Clarification / HITL #1: is_clear, clarity_reasoning, clarifying_questions,
      clarification_rounds, questions_asked, answers_given
    - Resolved search parameters: role, location, seniority, work_mode, target_currency, country_code
    - Search planning & HITL #2: search_plan, plan_approved_by_user
    - Fetching & retry loop: raw_fetched_count, deduped_postings, search_retries, sources_used
    - Parallel batch analysis (Send API): batch_analyses
    - Final synthesis & outputs: market_metrics, relevant_postings, market_brief, brief_markdown
    - Audit & edge-case resilience: assumptions, warnings
    """

    # --- Input & configuration ---
    request: HiringRequest
    user_id: str
    auto_approve_plan: bool
    min_postings_threshold: int
    batch_size: int

    # --- Clarity assessment & HITL #1 ---
    is_clear: bool
    clarity_reasoning: str
    clarifying_questions: list[str]
    clarification_rounds: int
    questions_asked: Annotated[list[str], _merge_unique_str]
    answers_given: list[str]

    # --- Resolved hiring parameters ---
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    target_currency: str
    country_code: str

    # --- Search plan & HITL #2 ---
    search_plan: Optional[SearchPlan]
    plan_approved_by_user: bool

    # --- Job postings collection & retry loop ---
    raw_fetched_count: int
    deduped_postings: list[JobPosting]
    search_retries: int
    sources_used: Annotated[list[str], _merge_unique_str]

    # --- Parallel batch analysis results (populated via Send() workers) ---
    batch_analyses: Annotated[list[BatchAnalysisResult], operator.add]

    # --- Aggregated metrics & final brief ---
    market_metrics: Optional[MarketMetrics]
    relevant_postings: list[JobPosting]
    market_brief: Optional[MarketBrief]
    brief_markdown: str

    # --- Audit trail & graceful degradation ---
    assumptions: Annotated[list[str], _merge_unique_str]
    warnings: Annotated[list[str], _merge_unique_str]


class BatchWorkerInput(TypedDict):
    """Payload dispatched to each parallel analyze_batch node via LangGraph Send()."""

    batch_index: int
    role: str
    location: str
    seniority: Optional[str]
    postings: list[dict[str, Any]]
