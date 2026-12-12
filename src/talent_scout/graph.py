"""Explicit LangGraph StateGraph orchestrating the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Union

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from talent_scout.config import Settings, build_chat_models, build_structured_runnable, get_settings
from talent_scout.models import (
    BatchAnalysisResult,
    BatchSkillExtraction,
    ClarificationAnswerResolution,
    ClarificationAssessment,
    HiringOutlook,
    HiringRequest,
    InsightItem,
    JobPosting,
    MarketBrief,
    MarketBriefDraft,
    MarketMetrics,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from talent_scout.normalization import (
    COUNTRY_CURRENCY_MAP,
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
    enforce_confidence_tag,
    extract_skills_deterministic,
)
from talent_scout.prompts import (
    BATCH_ANALYSIS_SYSTEM_PROMPT,
    BRIEF_WRITER_SYSTEM_PROMPT,
    CLARITY_RESOLUTION_PROMPT,
    CLARITY_SYSTEM_PROMPT,
    FETCH_TOOL_SYSTEM_PROMPT,
    PLAN_SEARCH_SYSTEM_PROMPT,
)
from talent_scout.state import BatchWorkerInput, ScoutState
from talent_scout.store import PersistentMemoryStore, load_user_preferences, save_user_preferences
from talent_scout.tools.jobs_api import (
    FetchRunBuffer,
    build_jobs_tools,
    reset_active_fetch_buffer,
    search_adzuna_jobs,
    search_public_jobs,
    set_active_fetch_buffer,
)

logger = logging.getLogger(__name__)


def _infer_country_heuristic(location: str) -> str:
    loc = (location or "").lower()
    if any(k in loc for k in ("india", "bangalore", "bengaluru", "hyderabad", "mumbai", "delhi", "pune", "chennai")):
        return "in"
    if any(k in loc for k in ("uk", "united kingdom", "london", "manchester", "edinburgh", "england")):
        return "gb"
    if any(k in loc for k in ("canada", "toronto", "vancouver", "montreal", "ottawa")):
        return "ca"
    if any(k in loc for k in ("australia", "sydney", "melbourne", "brisbane")):
        return "au"
    if any(k in loc for k in ("germany", "berlin", "munich", "hamburg", "frankfurt")):
        return "de"
    if any(k in loc for k in ("singapore",)):
        return "sg"
    if any(k in loc for k in ("france", "paris", "lyon")):
        return "fr"
    return "us"


def _format_answers_for_prompt(resume_payload: Any, questions: list[str]) -> tuple[str, list[str]]:
    """Normalize arbitrary Command(resume=...) shapes into prompt text and list[str]."""
    if isinstance(resume_payload, dict):
        if "answers" in resume_payload and isinstance(resume_payload["answers"], list):
            ans_list = [str(a).strip() for a in resume_payload["answers"]]
            formatted = "\n".join(
                f"Q: {questions[i] if i < len(questions) else f'Question {i+1}'}\nA: {ans}"
                for i, ans in enumerate(ans_list)
            )
            return formatted, ans_list
        if "answer" in resume_payload:
            ans_str = str(resume_payload["answer"]).strip()
            return ans_str, [ans_str]
        lines = [f"{k}: {v}" for k, v in resume_payload.items()]
        return "\n".join(lines), [str(v).strip() for v in resume_payload.values()]

    if isinstance(resume_payload, list):
        ans_list = [str(a).strip() for a in resume_payload]
        formatted = "\n".join(
            f"Q: {questions[i] if i < len(questions) else f'Question {i+1}'}\nA: {ans}"
            for i, ans in enumerate(ans_list)
        )
        return formatted, ans_list

    ans_str = str(resume_payload).strip()
    return ans_str, [ans_str]


def build_scout_graph(
    *,
    primary_llm: Optional[BaseChatModel] = None,
    fallback_llm: Optional[BaseChatModel] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    store: Optional[BaseStore] = None,
    settings: Optional[Settings] = None,
):
    """Build and compile the Talent Market Scout LangGraph StateGraph.

    Parameters allow dependency injection of LLMs, checkpointer, and Store for both
    production execution and deterministic automated testing.
    """
    cfg = settings or get_settings()
    if primary_llm is None:
        primary_llm, env_fallback = build_chat_models(cfg)
        if fallback_llm is None:
            fallback_llm = env_fallback

    tools = build_jobs_tools()
    tool_map = {t.name: t for t in tools}

    # ------------------------------------------------------------------
    # Node 1: intake_request
    # ------------------------------------------------------------------
    def intake_request(state: ScoutState, *, store: Optional[BaseStore] = None) -> dict[str, Any]:
        raw_req = state["request"]
        req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)
        user_id = state.get("user_id") or req.user_id or "default"

        remembered = load_user_preferences(store, user_id)
        assumptions: list[str] = []

        country_code = _infer_country_heuristic(req.location)
        target_currency = (req.currency or "").upper().strip()
        if not target_currency:
            if remembered.get("currency"):
                target_currency = str(remembered["currency"]).upper()
                assumptions.append(
                    f"Applied remembered preferred currency '{target_currency}' from long-term memory."
                )
            else:
                target_currency = COUNTRY_CURRENCY_MAP.get(country_code, cfg.default_currency)

        work_mode = req.work_mode
        if not work_mode and remembered.get("work_mode"):
            work_mode = str(remembered["work_mode"])
            assumptions.append(
                f"Applied remembered work mode preference '{work_mode}' from long-term memory."
            )

        # Persist explicitly specified user preferences into long-term Store
        pref_updates: dict[str, Any] = {}
        if req.currency:
            pref_updates["currency"] = req.currency.upper()
        if req.work_mode and req.work_mode != "any":
            pref_updates["work_mode"] = req.work_mode
        if pref_updates:
            save_user_preferences(store, user_id, pref_updates)

        return {
            "request": req,
            "user_id": user_id,
            "role": req.role.strip(),
            "location": req.location.strip(),
            "seniority": req.seniority,
            "work_mode": work_mode,
            "target_currency": target_currency,
            "country_code": country_code,
            "min_postings_threshold": state.get("min_postings_threshold", cfg.min_postings_threshold),
            "batch_size": state.get("batch_size", cfg.batch_size),
            "auto_approve_plan": state.get("auto_approve_plan", False),
            "clarification_rounds": state.get("clarification_rounds", 0),
            "search_retries": state.get("search_retries", 0),
            "raw_fetched_count": state.get("raw_fetched_count", 0),
            "deduped_postings": state.get("deduped_postings", []),
            "plan_approved_by_user": state.get("plan_approved_by_user", False),
            "assumptions": assumptions,
        }

    # ------------------------------------------------------------------
    # Node 2: assess_clarity
    # ------------------------------------------------------------------
    def assess_clarity(state: ScoutState) -> dict[str, Any]:
        req = state["request"]
        prompt = (
            f"Role: {state['role']}\n"
            f"Location: {state['location']}\n"
            f"Seniority: {state.get('seniority') or 'Not specified'}\n"
            f"Work mode: {state.get('work_mode') or 'Not specified'}\n"
            f"Currency: {state.get('target_currency')}\n"
            f"Extra notes: {req.notes or 'None'}"
        )
        runnable = build_structured_runnable(
            primary_llm, ClarificationAssessment, fallback_llm, cfg.llm_max_retries
        )
        try:
            assessment: ClarificationAssessment = runnable.invoke(
                [SystemMessage(content=CLARITY_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            questions = [q.strip() for q in assessment.questions if q.strip()][:3]
            is_clear = assessment.is_clear
            if not is_clear and not questions:
                questions = [
                    f"Could you specify the specialty or sub-discipline for '{state['role']}'?",
                    f"Which specific city or metro area within '{state['location']}' should we target (or statewide/remote)?",
                ]
            return {
                "is_clear": is_clear,
                "clarity_reasoning": assessment.reasoning,
                "clarifying_questions": questions,
                "role": (assessment.resolved_role or state["role"]).strip() if is_clear else state["role"],
                "location": (assessment.resolved_location or state["location"]).strip()
                if is_clear
                else state["location"],
                "country_code": (assessment.inferred_country_code or state["country_code"]).lower(),
            }
        except Exception as exc:
            logger.warning("Clarity assessment failed, using heuristic fallback: %s", exc)
            broad_roles = {"engineer", "developer", "manager", "analyst", "designer", "consultant"}
            role_is_vague = state["role"].strip().lower() in broad_roles
            loc_is_vague = state["location"].strip().lower() in {"texas", "california", "india", "usa", "us", "uk", "europe"}
            questions: list[str] = []
            if role_is_vague:
                questions.append(
                    f"What specific specialty or domain is this '{state['role']}' role (e.g., software, data, mechanical, civil)?"
                )
            if loc_is_vague:
                questions.append(
                    f"Should we search across all of '{state['location']}', or focus on a specific city/metro area?"
                )
            return {
                "is_clear": len(questions) == 0,
                "clarity_reasoning": "Heuristic fallback after LLM assessment error.",
                "clarifying_questions": questions,
                "warnings": [f"Clarity assessment fell back to heuristics: {exc}"],
            }

    # ------------------------------------------------------------------
    # Conditional Edge #1: clarify or skip
    # ------------------------------------------------------------------
    def route_after_clarity(state: ScoutState) -> str:
        if not state.get("is_clear", True) and state.get("clarification_rounds", 0) == 0:
            return "clarify_with_user"
        return "plan_search"

    # ------------------------------------------------------------------
    # Node 3: clarify_with_user (HITL Pause #1 via interrupt())
    # ------------------------------------------------------------------
    def clarify_with_user(state: ScoutState, *, store: Optional[BaseStore] = None) -> dict[str, Any]:
        questions = state.get("clarifying_questions", [])
        resume_payload = interrupt(
            {
                "type": "clarification",
                "questions": questions,
                "reasoning": state.get("clarity_reasoning", ""),
                "original_request": {
                    "role": state["role"],
                    "location": state["location"],
                    "seniority": state.get("seniority"),
                    "work_mode": state.get("work_mode"),
                    "currency": state.get("target_currency"),
                },
            }
        )

        formatted_answers, answer_list = _format_answers_for_prompt(resume_payload, questions)
        prompt = (
            f"Original role: {state['role']}\n"
            f"Original location: {state['location']}\n"
            f"Original seniority: {state.get('seniority') or 'Not specified'}\n"
            f"Original work_mode: {state.get('work_mode') or 'Not specified'}\n"
            f"Original currency: {state.get('target_currency')}\n\n"
            f"User's clarifying responses:\n{formatted_answers}"
        )

        runnable = build_structured_runnable(
            primary_llm, ClarificationAnswerResolution, fallback_llm, cfg.llm_max_retries
        )
        try:
            resolved: ClarificationAnswerResolution = runnable.invoke(
                [SystemMessage(content=CLARITY_RESOLUTION_PROMPT), HumanMessage(content=prompt)]
            )
            new_currency = (resolved.currency or state["target_currency"]).upper()
            new_work_mode = resolved.work_mode or state.get("work_mode")
            new_country = (resolved.inferred_country_code or _infer_country_heuristic(resolved.resolved_location)).lower()
            if resolved.currency or (resolved.work_mode and resolved.work_mode != "any"):
                save_user_preferences(
                    store,
                    state["user_id"],
                    {"currency": resolved.currency, "work_mode": resolved.work_mode},
                )
            return {
                "role": resolved.resolved_role.strip() or state["role"],
                "location": resolved.resolved_location.strip() or state["location"],
                "seniority": resolved.seniority or state.get("seniority"),
                "work_mode": new_work_mode,
                "target_currency": new_currency,
                "country_code": new_country,
                "clarification_rounds": 1,
                "questions_asked": questions,
                "answers_given": answer_list,
                "assumptions": resolved.assumptions,
            }
        except Exception as exc:
            logger.warning("Clarification resolution failed, applying direct merge: %s", exc)
            joined = " ".join(answer_list).strip()
            updated_role = f"{joined} {state['role']}".strip() if joined else state["role"]
            return {
                "role": updated_role,
                "clarification_rounds": 1,
                "questions_asked": questions,
                "answers_given": answer_list,
                "assumptions": [
                    f"Clarification resolution fell back to direct merge ({exc})."
                ],
            }

    # ------------------------------------------------------------------
    # Node 4: plan_search
    # ------------------------------------------------------------------
    def plan_search(state: ScoutState) -> dict[str, Any]:
        prompt = (
            f"Target role: {state['role']}\n"
            f"Location: {state['location']}\n"
            f"Inferred country_code: {state.get('country_code', 'us')}\n"
            f"Seniority: {state.get('seniority') or 'Any'}\n"
            f"Work mode: {state.get('work_mode') or 'Any'}"
        )
        runnable = build_structured_runnable(
            primary_llm, SearchPlan, fallback_llm, cfg.llm_max_retries
        )
        try:
            plan: SearchPlan = runnable.invoke(
                [SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            plan.country_code = (plan.country_code or state.get("country_code", "us")).lower()[:2]
        except Exception as exc:
            logger.warning("Search planning failed, using deterministic plan: %s", exc)
            base_role = state["role"]
            plan = SearchPlan(
                title_variants=[base_role],
                location=state["location"],
                country_code=state.get("country_code", "us"),
                date_range_days=30,
                target_postings=60,
                work_mode=state.get("work_mode"),  # type: ignore[arg-type]
            )
        return {
            "search_plan": plan,
            "country_code": plan.country_code,
        }

    def route_after_plan(state: ScoutState) -> str:
        if state.get("auto_approve_plan", False):
            return "fetch_postings"
        return "approve_plan"

    # ------------------------------------------------------------------
    # Node 5: approve_plan (Recommended HITL Pause #2 via interrupt())
    # ------------------------------------------------------------------
    def approve_plan(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        decision = interrupt(
            {
                "type": "plan_approval",
                "search_plan": plan.model_dump(),
                "message": "Review or edit the search plan before querying live job boards.",
            }
        )
        updated_plan = plan.model_copy()
        if isinstance(decision, dict):
            if decision.get("title_variants"):
                variants = [str(v).strip() for v in decision["title_variants"] if str(v).strip()]
                if variants:
                    updated_plan.title_variants = variants[:6]
            if decision.get("location"):
                updated_plan.location = str(decision["location"]).strip()
            if decision.get("country_code"):
                updated_plan.country_code = str(decision["country_code"]).strip().lower()[:2]
            if decision.get("date_range_days"):
                updated_plan.date_range_days = max(1, min(180, int(decision["date_range_days"])))
            if decision.get("target_postings"):
                updated_plan.target_postings = max(10, min(300, int(decision["target_postings"])))

        return {
            "search_plan": updated_plan,
            "location": updated_plan.location,
            "country_code": updated_plan.country_code,
            "plan_approved_by_user": True,
        }

    # ------------------------------------------------------------------
    # Node 6: fetch_postings (Tool calling bound to model)
    # ------------------------------------------------------------------
    def fetch_postings(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        buf = FetchRunBuffer(settings=cfg)
        token = set_active_fetch_buffer(buf)

        try:
            model_with_tools = primary_llm.bind_tools(tools).with_retry(stop_after_attempt=2)
            messages: list[Any] = [
                SystemMessage(content=FETCH_TOOL_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Execute this SearchPlan (retry #{state.get('search_retries', 0)}):\n"
                        f"{json.dumps(plan.model_dump(), indent=2)}\n"
                        f"Already collected deduplicated postings so far: {len(state.get('deduped_postings', []))}."
                    )
                ),
            ]

            for _turn in range(3):
                ai_msg: AIMessage = model_with_tools.invoke(messages)
                messages.append(ai_msg)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    break
                for tc in tool_calls:
                    t_name = tc.get("name", "")
                    t_args = tc.get("args", {}) or {}
                    t_id = tc.get("id", "call_0")
                    tool_fn = tool_map.get(t_name)
                    if tool_fn is None:
                        result_payload = {"error": f"Unknown tool '{t_name}'."}
                    else:
                        try:
                            result_payload = tool_fn.invoke(t_args)
                        except Exception as exc:
                            result_payload = {"error": f"Tool '{t_name}' failed: {exc}"}
                            buf.warnings.append(f"Tool {t_name} raised error: {exc}")
                    messages.append(
                        ToolMessage(
                            content=json.dumps(result_payload, default=str),
                            tool_call_id=t_id,
                        )
                    )
        except Exception as exc:
            logger.warning("Tool-calling loop failed, executing fallback search: %s", exc)
            buf.warnings.append(f"Model tool-calling failed ({exc}); executed direct search fallback.")
            search_adzuna_jobs.invoke(
                {
                    "query": plan.title_variants[0],
                    "location": plan.location,
                    "country_code": plan.country_code,
                    "max_days_old": plan.date_range_days,
                    "max_results": min(100, plan.target_postings),
                }
            )
            if not buf.postings:
                search_public_jobs.invoke(
                    {
                        "query": plan.title_variants[0],
                        "location": plan.location,
                        "remote_only": plan.work_mode == "remote",
                        "max_results": 40,
                    }
                )
        finally:
            reset_active_fetch_buffer(token)

        # Safety net: if model returned without calling any tools at all
        if not buf.postings and not buf.sources_used and not buf.warnings:
            token2 = set_active_fetch_buffer(buf)
            try:
                search_adzuna_jobs.invoke(
                    {
                        "query": plan.title_variants[0],
                        "location": plan.location,
                        "country_code": plan.country_code,
                        "max_days_old": plan.date_range_days,
                        "max_results": min(100, plan.target_postings),
                    }
                )
                if not buf.postings:
                    search_public_jobs.invoke(
                        {
                            "query": plan.title_variants[0],
                            "location": plan.location,
                            "remote_only": plan.work_mode == "remote",
                            "max_results": 40,
                        }
                    )
            finally:
                reset_active_fetch_buffer(token2)

        existing = list(state.get("deduped_postings", []))
        combined = existing + buf.postings
        deduped = deduplicate_postings(combined)
        raw_count = state.get("raw_fetched_count", 0) + len(buf.postings)

        return {
            "raw_fetched_count": raw_count,
            "deduped_postings": deduped,
            "sources_used": sorted(buf.sources_used),
            "warnings": buf.warnings,
        }

    # ------------------------------------------------------------------
    # Conditional Edge #2 + Send() Fan-out
    # ------------------------------------------------------------------
    def route_after_fetch(state: ScoutState) -> Union[str, list[Send]]:
        deduped = state.get("deduped_postings", [])
        retries = state.get("search_retries", 0)
        threshold = state.get("min_postings_threshold", cfg.min_postings_threshold)

        if len(deduped) < threshold and retries < 2:
            return "broaden_search"

        if not deduped:
            return "merge_analysis"

        chunk_size = max(5, int(state.get("batch_size", cfg.batch_size)))
        sends: list[Send] = []
        for idx in range(0, len(deduped), chunk_size):
            chunk = deduped[idx : idx + chunk_size]
            payload: BatchWorkerInput = {
                "batch_index": idx // chunk_size,
                "role": state["role"],
                "location": state["location"],
                "seniority": state.get("seniority"),
                "postings": [
                    {
                        "posting_id": p.posting_id,
                        "title": p.title,
                        "company": p.company,
                        "location": p.location,
                        "description": p.description[:750],
                    }
                    for p in chunk
                ],
            }
            sends.append(Send("analyze_batch", payload))
        return sends

    # ------------------------------------------------------------------
    # Node 7: broaden_search (at most 2 retries)
    # ------------------------------------------------------------------
    def broaden_search(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        next_retry = state.get("search_retries", 0) + 1
        updated = plan.model_copy(deep=True)
        assumptions: list[str] = []

        if next_retry == 1:
            updated.date_range_days = max(60, min(90, updated.date_range_days * 2))
            updated.target_postings = max(updated.target_postings, 100)
            # Add broader adjacent title variant if only 1-2 exist
            base = state["role"]
            for candidate in [base, base.replace("Senior ", "").replace("Lead ", ""), f"{base} Specialist"]:
                c_clean = candidate.strip()
                if c_clean and c_clean not in updated.title_variants and len(updated.title_variants) < 6:
                    updated.title_variants.append(c_clean)
            note = (
                f"Retry 1: Widened date range to {updated.date_range_days} days and expanded "
                f"title variants to {updated.title_variants}."
            )
            updated.broadening_notes.append(note)
            assumptions.append(note)
        else:
            updated.date_range_days = 90
            old_loc = updated.location
            if "," in old_loc:
                updated.location = old_loc.split(",")[-1].strip()
            else:
                updated.location = "Remote"
                updated.work_mode = "any"
            note = (
                f"Retry 2: Broadened location from '{old_loc}' to '{updated.location}' "
                f"and date range to 90 days."
            )
            updated.broadening_notes.append(note)
            assumptions.append(note)

        return {
            "search_retries": next_retry,
            "search_plan": updated,
            "assumptions": assumptions,
        }

    # ------------------------------------------------------------------
    # Node 8: analyze_batch (parallel worker invoked via Send())
    # ------------------------------------------------------------------
    def analyze_batch(batch_input: BatchWorkerInput) -> dict[str, Any]:
        batch_index = batch_input["batch_index"]
        postings_data = batch_input["postings"]
        role = batch_input["role"]
        location = batch_input["location"]
        seniority = batch_input.get("seniority")

        prompt = (
            f"Target role: {role} (Seniority: {seniority or 'Any'}) in {location}\n"
            f"Batch #{batch_index} ({len(postings_data)} postings):\n"
            f"{json.dumps(postings_data, ensure_ascii=False)}"
        )

        runnable = build_structured_runnable(
            primary_llm, BatchSkillExtraction, fallback_llm, cfg.llm_max_retries
        )
        valid_ids = {p["posting_id"] for p in postings_data}
        skill_counts: dict[str, int] = {}
        relevant_ids: list[str] = []
        observations: list[str] = []
        used_fallback = False

        try:
            extraction: BatchSkillExtraction = runnable.invoke(
                [SystemMessage(content=BATCH_ANALYSIS_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            seen_rel: set[str] = set()
            for item in extraction.items:
                if item.posting_id not in valid_ids:
                    continue
                if item.is_relevant and item.posting_id not in seen_rel:
                    seen_rel.add(item.posting_id)
                    relevant_ids.append(item.posting_id)
                    # Count each canonicalized skill AT MOST ONCE per posting
                    per_posting_skills = {
                        canonicalize_skill(s) for s in item.extracted_skills if canonicalize_skill(s)
                    }
                    for sk in per_posting_skills:
                        skill_counts[sk] = skill_counts.get(sk, 0) + 1
            observations = [o.strip() for o in extraction.market_observations if o.strip()]
            # If LLM returned 0 items despite non-empty input, treat as failure to trigger deterministic fallback
            if postings_data and not extraction.items:
                raise ValueError("Empty BatchSkillExtraction items returned.")
        except Exception as exc:
            logger.warning("Batch %d LLM extraction failed, using deterministic extractor: %s", batch_index, exc)
            used_fallback = True
            for p in postings_data:
                relevant_ids.append(p["posting_id"])
                for sk in extract_skills_deterministic(p["title"], p["description"]):
                    skill_counts[sk] = skill_counts.get(sk, 0) + 1
            observations = [f"Batch #{batch_index} used deterministic keyword skill extraction after LLM error."]

        result = BatchAnalysisResult(
            batch_index=batch_index,
            total_in_batch=len(postings_data),
            relevant_posting_ids=relevant_ids,
            skill_counts=skill_counts,
            observations=observations,
            used_fallback_extractor=used_fallback,
        )
        return {"batch_analyses": [result]}

    # ------------------------------------------------------------------
    # Node 9: merge_analysis
    # ------------------------------------------------------------------
    def merge_analysis(state: ScoutState) -> dict[str, Any]:
        deduped = state.get("deduped_postings", [])
        batch_results = state.get("batch_analyses", [])
        raw_count = state.get("raw_fetched_count", len(deduped))
        target_currency = state.get("target_currency", cfg.default_currency)
        threshold = state.get("min_postings_threshold", cfg.min_postings_threshold)

        metrics, relevant_postings = compute_market_metrics(
            raw_count=raw_count,
            deduped_postings=deduped,
            batch_results=batch_results,
            target_currency=target_currency,
        )

        warnings: list[str] = []
        if metrics.total_relevant == 0:
            warnings.append(
                "Zero relevant postings remained after search and retries; market brief reflects an empty sample."
            )
        elif len(deduped) < threshold and state.get("search_retries", 0) >= 2:
            warnings.append(
                f"Low posting volume ({metrics.total_relevant} relevant postings) even after 2 search broadening retries."
            )

        fallback_batches = sum(1 for b in batch_results if b.used_fallback_extractor)
        if fallback_batches:
            warnings.append(
                f"{fallback_batches} batch(es) used deterministic skill extraction fallback due to LLM errors."
            )

        predicted_excluded = sum(
            1
            for p in relevant_postings
            if p.salary_is_predicted and p.salary_annual_normalized is None
        )
        assumptions: list[str] = []
        if predicted_excluded:
            assumptions.append(
                f"Excluded {predicted_excluded} Adzuna ML-predicted salary estimate(s) without employer-disclosed pay from disclosure rate and salary percentiles."
            )

        return {
            "market_metrics": metrics,
            "relevant_postings": relevant_postings,
            "assumptions": assumptions,
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Node 10: write_brief
    # ------------------------------------------------------------------
    def write_brief(state: ScoutState) -> dict[str, Any]:
        metrics = state["market_metrics"]
        assert metrics is not None
        batch_results = state.get("batch_analyses", [])
        observations: list[str] = []
        for b in sorted(batch_results, key=lambda x: x.batch_index):
            observations.extend(b.observations)

        run_notes = RunNotes(
            questions_asked=list(state.get("questions_asked", [])),
            answers_given=list(state.get("answers_given", [])),
            plan_approved_by_user=bool(state.get("plan_approved_by_user", False)),
            postings_fetched_raw=metrics.total_fetched_raw,
            postings_deduplicated=metrics.total_deduplicated,
            postings_analysed=metrics.total_relevant,
            batches_processed=len(batch_results),
            search_retries=state.get("search_retries", 0),
            sources_used=list(state.get("sources_used", [])),
            assumptions=list(state.get("assumptions", [])),
            warnings=list(state.get("warnings", [])),
        )

        prompt = (
            f"Role: {state['role']}\n"
            f"Location: {state['location']}\n"
            f"Seniority: {state.get('seniority') or 'Any'}\n"
            f"Work mode: {state.get('work_mode') or 'Any'}\n\n"
            f"Verified MarketMetrics JSON:\n{metrics.model_dump_json(indent=2)}\n\n"
            f"Batch Observations:\n{json.dumps(observations[:15], indent=2)}\n\n"
            f"Run Notes:\n{run_notes.model_dump_json(indent=2)}"
        )

        draft: Optional[MarketBriefDraft] = None
        runnable = build_structured_runnable(
            primary_llm, MarketBriefDraft, fallback_llm, cfg.llm_max_retries
        )
        try:
            draft = runnable.invoke(
                [SystemMessage(content=BRIEF_WRITER_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
        except Exception as exc:
            logger.warning("Brief writer LLM failed, generating deterministic fallback brief: %s", exc)
            run_notes.warnings.append(f"Brief narrative fell back to deterministic summary ({exc}).")
            draft = _deterministic_brief_fallback(state["role"], state["location"], metrics)

        # Deterministic grounding guardrail on confidence tags & posting counts
        grounded_insights: list[InsightItem] = []
        for item in draft.insights:
            max_cap = (
                metrics.salary_disclosed_count
                if item.dimension == "Compensation"
                else metrics.total_relevant
            )
            clamped_count = max(0, min(item.posting_count, max_cap))
            enforced_tag = enforce_confidence_tag(item.dimension, clamped_count)
            rationale = item.rationale
            if item.confidence != enforced_tag:
                rationale = f"Backed by {clamped_count} posting(s); threshold assigns {enforced_tag} confidence."
            grounded_insights.append(
                item.model_copy(
                    update={
                        "posting_count": clamped_count,
                        "confidence": enforced_tag,
                        "rationale": rationale,
                    }
                )
            )

        brief = MarketBrief(
            role=state["role"],
            location=state["location"],
            summary=draft.summary,
            insights=grounded_insights,
            recommendations=draft.recommendations,
            hiring_outlook=draft.hiring_outlook,
            metrics=metrics,
            run_notes=run_notes,
        )
        return {
            "market_brief": brief,
            "brief_markdown": brief.to_markdown(),
        }

    # ------------------------------------------------------------------
    # Assemble explicit LangGraph StateGraph
    # ------------------------------------------------------------------
    builder = StateGraph(ScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("assess_clarity", assess_clarity)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("merge_analysis", merge_analysis)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {
            "clarify_with_user": "clarify_with_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_with_user", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_plan": "approve_plan",
            "fetch_postings": "fetch_postings",
        },
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyze_batch", "merge_analysis"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else PersistentMemoryStore(cfg.store_persist_path)

    return builder.compile(checkpointer=active_checkpointer, store=active_store)


def _deterministic_brief_fallback(role: str, location: str, metrics: MarketMetrics) -> MarketBriefDraft:
    """Fallback narrative generator when LLM structured brief writing fails completely."""
    cur = metrics.target_currency
    if metrics.total_relevant == 0:
        return MarketBriefDraft(
            summary=(
                f"No active {role} postings were retrieved for {location} across queried job boards after retries. "
                "Consider broadening geographic targeting or adjacent job titles before launching a campaign."
            ),
            insights=[
                InsightItem(
                    dimension="Demand & Volume",
                    finding=f"0 relevant postings found for {role} in {location}.",
                    confidence="Low",
                    posting_count=0,
                    rationale="Empty result set after broadening retries.",
                ),
                InsightItem(
                    dimension="Compensation",
                    finding="No salary data available due to zero matching postings.",
                    confidence="Low",
                    posting_count=0,
                    rationale="0 postings disclosed pay.",
                ),
                InsightItem(
                    dimension="Skills",
                    finding="Insufficient posting text to rank employer skill requirements.",
                    confidence="Low",
                    posting_count=0,
                    rationale="0 relevant postings analysed.",
                ),
            ],
            recommendations=Recommendations(
                suggested_job_title=role,
                salary_band="Insufficient disclosed market pay data; benchmark internally before posting.",
                top_skills_to_lead=[],
                sourcing_notes="Broaden to remote or regional metro areas and test adjacent job titles.",
            ),
            hiring_outlook=HiringOutlook(
                label="Hard to fill",
                reason="Very thin or zero live market supply captured in current search parameters.",
            ),
        )

    sal_band = (
        f"{cur} {metrics.salary_p25:,.0f} – {cur} {metrics.salary_p75:,.0f} "
        f"(median {cur} {metrics.salary_median:,.0f} annual)"
        if metrics.salary_median is not None
        else f"Undisclosed (0/{metrics.total_relevant} postings listed pay)"
    )
    top_sk = [s.skill for s in metrics.top_skills[:5]]
    outlook_label = (
        "Competitive"
        if metrics.total_relevant >= 25
        else ("Hard to fill" if metrics.total_relevant < 8 else "Competitive")
    )
    return MarketBriefDraft(
        summary=(
            f"Analysed {metrics.total_relevant} relevant {role} postings in {location}. "
            f"{metrics.recency_summary} "
            f"Pay was disclosed in {metrics.salary_disclosure_rate:.0%} of postings."
        ),
        insights=[
            InsightItem(
                dimension="Demand & Volume",
                finding=f"Captured {metrics.total_relevant} relevant openings. {metrics.recency_summary}",
                confidence=enforce_confidence_tag("Demand & Volume", metrics.total_relevant),
                posting_count=metrics.total_relevant,
                rationale="Derived directly from deduplicated relevant postings.",
            ),
            InsightItem(
                dimension="Compensation",
                finding=f"Annualized compensation benchmark ({cur}): {sal_band}.",
                confidence=enforce_confidence_tag("Compensation", metrics.salary_disclosed_count),
                posting_count=metrics.salary_disclosed_count,
                rationale=f"Based on {metrics.salary_disclosed_count} pay-disclosing postings.",
            ),
            InsightItem(
                dimension="Skills",
                finding=(
                    f"Most requested skills: {', '.join(top_sk)}."
                    if top_sk
                    else "No dominant technical skills extracted."
                ),
                confidence=enforce_confidence_tag("Skills", metrics.total_relevant),
                posting_count=metrics.total_relevant,
                rationale="Skills counted at most once per posting with variant merging.",
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band=sal_band,
            top_skills_to_lead=top_sk,
            sourcing_notes="Include transparent pay range in job ads if disclosure is low in this market.",
        ),
        hiring_outlook=HiringOutlook(
            label=outlook_label,  # type: ignore[arg-type]
            reason=f"{metrics.total_relevant} active postings across {len(metrics.top_employers)} identified employers.",
        ),
    )
