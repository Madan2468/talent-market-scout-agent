"""End-to-end tests for LangGraph StateGraph routing, HITL interrupt/resume, Send() batching, retries, and Store memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
import respx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import (
    BatchSkillExtraction,
    ClarificationAnswerResolution,
    ClarificationAssessment,
    HiringOutlook,
    HiringRequest,
    InsightItem,
    MarketBriefDraft,
    PostingSkillsItem,
    Recommendations,
    SearchPlan,
)
from talent_scout.store import PersistentMemoryStore
from talent_scout.tools.jobs_api import ADZUNA_BASE_URL


class FakeStructuredAndToolModel(BaseChatModel):
    """Deterministic fake BaseChatModel supporting bind_tools() and with_structured_output()."""

    scenario: str = "clear"
    fail_brief_writer: bool = False
    fail_batch_analysis: bool = False
    tool_call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-scout-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Tool-calling loop in fetch_postings
        last = messages[-1]
        if last.type == "tool":
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Fetched job postings."))]
            )
        self.tool_call_count += 1
        is_in = self.scenario in ("clear", "large")
        country = "in" if is_in else "us"
        loc = "Bangalore" if is_in else "Austin, TX"
        query = "Data Analyst" if is_in else "Software Engineer"
        ai = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "query": query,
                        "location": loc,
                        "country_code": country,
                        "max_days_old": 30,
                        "max_results": 250 if self.scenario == "large" else 40,
                    },
                    "id": f"call_{self.tool_call_count}",
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=ai)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def _respond(messages: list[BaseMessage]) -> Any:
            human_text = str(messages[-1].content)

            if schema is ClarificationAssessment:
                if self.scenario == "ambiguous" and "Engineer" in human_text and "Texas" in human_text:
                    return ClarificationAssessment(
                        is_clear=False,
                        reasoning="'Engineer' could mean software, civil, or mechanical, and 'Texas' could mean statewide or a specific city.",
                        questions=[
                            "Which engineering discipline are you hiring for (e.g., Software, Civil, Mechanical)?",
                            "Are you targeting all of Texas or a specific metro such as Austin or Dallas?",
                        ],
                        inferred_country_code="us",
                    )
                is_in = self.scenario in ("clear", "large")
                return ClarificationAssessment(
                    is_clear=True,
                    reasoning="Role and city are specific.",
                    questions=[],
                    resolved_role="Data Analyst" if is_in else "Software Engineer",
                    resolved_location="Bangalore" if is_in else "Austin, TX",
                    inferred_country_code="in" if is_in else "us",
                )

            if schema is ClarificationAnswerResolution:
                return ClarificationAnswerResolution(
                    resolved_role="Backend Software Engineer",
                    resolved_location="Austin, TX",
                    seniority="Senior",
                    work_mode="hybrid",
                    currency="USD",
                    inferred_country_code="us",
                    assumptions=["Focused search on Austin metro based on user answer."]
                    if "Austin" in human_text
                    else ["User gave broad preference; defaulted to Software Engineer across Texas."],
                )

            if schema is SearchPlan:
                is_in = self.scenario in ("clear", "large")
                return SearchPlan(
                    title_variants=["Data Analyst", "Business Data Analyst"]
                    if is_in
                    else ["Software Engineer", "Backend Engineer"],
                    location="Bangalore" if is_in else "Austin, TX",
                    country_code="in" if is_in else "us",
                    date_range_days=30,
                    target_postings=250 if self.scenario == "large" else 40,
                )

            if schema is BatchSkillExtraction:
                if self.fail_batch_analysis:
                    raise RuntimeError("Simulated malformed LLM batch output")
                # Parse postings JSON from prompt
                json_start = human_text.find("[")
                postings = json.loads(human_text[json_start:]) if json_start != -1 else []
                items = [
                    PostingSkillsItem(
                        posting_id=p["posting_id"],
                        is_relevant=True,
                        extracted_skills=["SQL", "Postgres", "Python", "PowerBI"],
                    )
                    for p in postings
                ]
                return BatchSkillExtraction(
                    items=items,
                    market_observations=["Strong demand for SQL + Python + BI stack."],
                )

            if schema is MarketBriefDraft:
                if self.fail_brief_writer:
                    raise ValueError("Simulated malformed brief output")
                return MarketBriefDraft(
                    summary=(
                        "Hiring demand for this role is active with strong emphasis on SQL, PostgreSQL, and Python. "
                        "Compensation disclosure is solid, giving clear benchmarks for client budgeting."
                    ),
                    insights=[
                        InsightItem(
                            dimension="Demand & Volume",
                            finding="Active hiring across multiple employers in the target market.",
                            confidence="High",  # Deliberately test clamping if count is low!
                            posting_count=999,  # Deliberately oversized to test guardrail clamping!
                            rationale="Observed in collected postings.",
                        ),
                        InsightItem(
                            dimension="Compensation",
                            finding="Annualized salary band clusters tightly around the median.",
                            confidence="High",
                            posting_count=999,
                            rationale="Based on pay-disclosing postings.",
                        ),
                        InsightItem(
                            dimension="Skills",
                            finding="SQL, PostgreSQL, and Python lead employer requirements.",
                            confidence="High",
                            posting_count=999,
                            rationale="Counted once per posting with variant merging.",
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_job_title="Data Analyst",
                        salary_band="Median benchmarked from market IQR",
                        top_skills_to_lead=["SQL", "PostgreSQL", "Python", "Power BI"],
                        sourcing_notes="Lead with transparent salary band and core analytics stack.",
                    ),
                    hiring_outlook=HiringOutlook(
                        label="Competitive",
                        reason="Multiple employers competing for overlapping SQL/Python talent.",
                    ),
                )

            raise TypeError(f"Unexpected schema {schema}")

        return RunnableLambda(_respond)


def _mock_adzuna_results(count: int, currency_in: bool = True) -> list[dict[str, Any]]:
    return [
        {
            "id": f"job-{i}",
            "title": "Data Analyst" if currency_in else "Backend Software Engineer",
            "company": {"display_name": f"Employer {i}"},
            "location": {"display_name": "Bangalore" if currency_in else "Austin, TX"},
            "description": "Requires SQL, Postgres, Python, and Power BI.",
            "salary_min": 900_000 + i * 10_000 if currency_in else 120_000 + i * 1_000,
            "salary_max": 1_200_000 + i * 10_000 if currency_in else 150_000 + i * 1_000,
            "created": "2026-12-08T10:00:00Z",
            "redirect_url": f"https://adzuna.example/job/{i}",
        }
        for i in range(count)
    ]


@respx.mock
def test_clear_request_skips_clarification_and_produces_brief(tmp_path: Path) -> None:
    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(
        return_value=httpx.Response(200, json={"results": _mock_adzuna_results(20, currency_in=True)})
    )
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=10,
        batch_size=40,
        store_persist_path=str(tmp_path / "store.json"),
    )
    store = PersistentMemoryStore(settings.store_persist_path)
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="clear"),
        checkpointer=MemorySaver(),
        store=store,
        settings=settings,
    )
    config = {"configurable": {"thread_id": "thread-clear-1"}}
    result = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", currency="INR", user_id="u1"),
            "auto_approve_plan": True,
        },
        config=config,
    )

    brief = result["market_brief"]
    assert brief is not None
    assert brief.role == "Data Analyst"
    assert brief.metrics.total_relevant == 20
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.search_retries == 0
    # Guardrail clamped 999 -> 20 and High (25 threshold) -> Medium (20 postings)
    vol_insight = next(i for i in brief.insights if i.dimension == "Demand & Volume")
    assert vol_insight.posting_count == 20
    assert vol_insight.confidence == "Medium"
    assert "# Talent Market Brief: Data Analyst — Bangalore" in result["brief_markdown"]


@respx.mock
def test_ambiguous_request_triggers_both_hitl_pauses_and_resumes(tmp_path: Path) -> None:
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(
        return_value=httpx.Response(200, json={"results": _mock_adzuna_results(18, currency_in=False)})
    )
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=10,
        store_persist_path=str(tmp_path / "store.json"),
    )
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="ambiguous"),
        checkpointer=MemorySaver(),
        store=PersistentMemoryStore(settings.store_persist_path),
        settings=settings,
    )
    config = {"configurable": {"thread_id": "thread-ambig-1"}}

    # 1. Start run -> pauses at clarify_with_user
    graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas", user_id="u2")},
        config=config,
    )
    snap1 = graph.get_state(config)
    intr1 = snap1.tasks[0].interrupts[0].value
    assert intr1["type"] == "clarification"
    assert len(intr1["questions"]) == 2

    # 2. Resume clarification -> pauses at approve_plan (second pause)
    graph.invoke(
        Command(resume={"answers": ["Backend Software Engineer, Senior", "Austin, TX only"]}),
        config=config,
    )
    snap2 = graph.get_state(config)
    intr2 = snap2.tasks[0].interrupts[0].value
    assert intr2["type"] == "plan_approval"

    # 3. Resume plan approval with user edit -> completes brief
    final = graph.invoke(
        Command(
            resume={
                "approved": True,
                "title_variants": ["Backend Software Engineer", "Senior Backend Engineer"],
                "location": "Austin, TX",
                "date_range_days": 45,
                "target_postings": 40,
            }
        ),
        config=config,
    )
    brief = final["market_brief"]
    assert brief.run_notes.plan_approved_by_user is True
    assert len(brief.run_notes.questions_asked) == 2
    assert len(brief.run_notes.answers_given) == 2
    assert brief.metrics.total_relevant == 18


@respx.mock
def test_search_retries_capped_at_two_when_too_few_postings(tmp_path: Path) -> None:
    # Always return only 3 postings (< threshold 10)
    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(
        return_value=httpx.Response(200, json={"results": _mock_adzuna_results(3, currency_in=True)})
    )
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=10,
        store_persist_path=str(tmp_path / "store.json"),
    )
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="clear"),
        checkpointer=MemorySaver(),
        store=PersistentMemoryStore(settings.store_persist_path),
        settings=settings,
    )
    config = {"configurable": {"thread_id": "thread-retry-1"}}
    final = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "auto_approve_plan": True,
        },
        config=config,
    )
    brief = final["market_brief"]
    assert brief.run_notes.search_retries == 2
    assert any("after 2 search broadening retries" in w for w in brief.run_notes.warnings)


@respx.mock
def test_large_volume_over_200_fans_out_parallel_send_batches(tmp_path: Path) -> None:
    # 5 pages * 50 = 250 raw postings (capped at 220 or 250)
    for page in range(1, 6):
        offset = (page - 1) * 50
        items = [
            {
                "id": f"big-{offset + i}",
                "title": f"Data Analyst {offset + i}",
                "company": {"display_name": f"Firm {(offset + i) % 10}"},
                "location": {"display_name": "Bangalore"},
                "description": "SQL, Postgres, Python, Tableau",
                "salary_min": 1_000_000,
                "salary_max": 1_400_000,
                "created": "2026-12-09T10:00:00Z",
                "redirect_url": f"https://adzuna.example/big/{offset + i}",
            }
            for i in range(50)
        ]
        respx.get(f"{ADZUNA_BASE_URL}/in/search/{page}").mock(
            return_value=httpx.Response(200, json={"results": items})
        )

    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=15,
        batch_size=40,
        store_persist_path=str(tmp_path / "store.json"),
    )
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="large"),
        checkpointer=MemorySaver(),
        store=PersistentMemoryStore(settings.store_persist_path),
        settings=settings,
    )
    # Use 220 postings (since scenario="large" asks for 250, Adzuna returns 250 -> ceil(250/40)=7 batches!)
    final = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "auto_approve_plan": True,
        },
        config={"configurable": {"thread_id": "thread-large-1"}},
    )
    brief = final["market_brief"]
    assert brief.metrics.total_relevant == 250
    assert brief.run_notes.batches_processed == 7
    vol_insight = next(i for i in brief.insights if i.dimension == "Demand & Volume")
    assert vol_insight.confidence == "High"


@respx.mock
def test_zero_postings_and_llm_failure_fallbacks_never_crash(tmp_path: Path) -> None:
    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(return_value=httpx.Response(500))
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(return_value=httpx.Response(500))
    respx.get("https://remotive.com/api/remote-jobs").mock(return_value=httpx.Response(500))
    respx.get("https://www.themuse.com/api/public/jobs").mock(return_value=httpx.Response(500))
    respx.get("https://www.arbeitnow.com/api/job-board-api").mock(return_value=httpx.Response(500))

    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=5,
        store_persist_path=str(tmp_path / "store.json"),
    )
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(
            scenario="clear", fail_batch_analysis=True, fail_brief_writer=True
        ),
        checkpointer=MemorySaver(),
        store=PersistentMemoryStore(settings.store_persist_path),
        settings=settings,
    )
    final = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "auto_approve_plan": True,
        },
        config={"configurable": {"thread_id": "thread-zero-1"}},
    )
    brief = final["market_brief"]
    assert brief.metrics.total_relevant == 0
    assert brief.run_notes.search_retries == 2
    assert brief.hiring_outlook.label == "Hard to fill"


@respx.mock
def test_long_term_memory_store_remembers_currency_across_threads(tmp_path: Path) -> None:
    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(
        return_value=httpx.Response(200, json={"results": _mock_adzuna_results(15, currency_in=True)})
    )
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(
        return_value=httpx.Response(200, json={"results": _mock_adzuna_results(15, currency_in=False)})
    )
    store_path = tmp_path / "mem_store.json"
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=10,
        store_persist_path=str(store_path),
    )
    store = PersistentMemoryStore(store_path)
    graph = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="clear"),
        checkpointer=MemorySaver(),
        store=store,
        settings=settings,
    )

    # Run 1: User explicitly specifies GBP
    graph.invoke(
        {
            "request": HiringRequest(
                role="Data Analyst", location="Bangalore", currency="GBP", user_id="csm_alice"
            ),
            "auto_approve_plan": True,
        },
        config={"configurable": {"thread_id": "thread-mem-1"}},
    )

    # Run 2 (new thread, even with a fresh PersistentMemoryStore loaded from disk):
    # currency omitted -> recalls GBP!
    store2 = PersistentMemoryStore(store_path)
    graph2 = build_scout_graph(
        primary_llm=FakeStructuredAndToolModel(scenario="clear"),
        checkpointer=MemorySaver(),
        store=store2,
        settings=settings,
    )
    final2 = graph2.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", user_id="csm_alice"),
            "auto_approve_plan": True,
        },
        config={"configurable": {"thread_id": "thread-mem-2"}},
    )
    brief2 = final2["market_brief"]
    assert brief2.metrics.target_currency == "GBP"
    assert any("remembered preferred currency 'GBP'" in a for a in brief2.run_notes.assumptions)
