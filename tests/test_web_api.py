"""FastAPI endpoint and security tests covering HITL, headers, session isolation, validation, and rate limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
import respx
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import (
    BatchSkillExtraction,
    ClarificationAnswerResolution,
    ClarificationAssessment,
    HiringOutlook,
    InsightItem,
    MarketBriefDraft,
    PostingSkillsItem,
    Recommendations,
    SearchPlan,
)
from talent_scout.security import AbuseGuard, SessionManager
from talent_scout.store import PersistentMemoryStore
from talent_scout.tools.jobs_api import ADZUNA_BASE_URL
from talent_scout.web import create_app


class _WebTestLLM(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "web-test-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if messages[-1].type == "tool":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Done"))])
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_adzuna_jobs",
                                "args": {
                                    "query": "Backend Engineer",
                                    "location": "Austin, TX",
                                    "country_code": "us",
                                    "max_days_old": 30,
                                    "max_results": 30,
                                },
                                "id": "call_web_1",
                            }
                        ],
                    )
                )
            ]
        )

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def _respond(messages: list[BaseMessage]) -> Any:
            text = str(messages[-1].content)
            if schema is ClarificationAssessment:
                return ClarificationAssessment(
                    is_clear=False,
                    reasoning="Ambiguous engineering discipline and Texas scope.",
                    questions=["Which engineering discipline?", "Which city in Texas?"],
                    inferred_country_code="us",
                )
            if schema is ClarificationAnswerResolution:
                return ClarificationAnswerResolution(
                    resolved_role="Backend Engineer",
                    resolved_location="Austin, TX",
                    currency="USD",
                    inferred_country_code="us",
                )
            if schema is SearchPlan:
                return SearchPlan(
                    title_variants=["Backend Engineer"],
                    location="Austin, TX",
                    country_code="us",
                    date_range_days=30,
                    target_postings=30,
                )
            if schema is BatchSkillExtraction:
                postings = json.loads(text[text.find("[") :])
                return BatchSkillExtraction(
                    items=[
                        PostingSkillsItem(
                            posting_id=p["posting_id"],
                            is_relevant=True,
                            extracted_skills=["Python", "PostgreSQL"],
                        )
                        for p in postings
                    ]
                )
            return MarketBriefDraft(
                summary="Steady demand for Backend Engineers in Austin, TX.",
                insights=[
                    InsightItem(
                        dimension="Demand & Volume",
                        finding="16 openings captured.",
                        confidence="Medium",
                        posting_count=16,
                        rationale="Observed postings.",
                    ),
                    InsightItem(
                        dimension="Compensation",
                        finding="Competitive annual salaries.",
                        confidence="High",
                        posting_count=16,
                        rationale="16 pay disclosures.",
                    ),
                    InsightItem(
                        dimension="Skills",
                        finding="Python and PostgreSQL lead.",
                        confidence="Medium",
                        posting_count=16,
                        rationale="Extracted per posting.",
                    ),
                ],
                recommendations=Recommendations(
                    suggested_job_title="Backend Engineer",
                    salary_band="USD 120,000 - 150,000",
                    top_skills_to_lead=["Python", "PostgreSQL"],
                    sourcing_notes="Highlight hybrid flexibility.",
                ),
                hiring_outlook=HiringOutlook(
                    label="Competitive",
                    reason="Strong overlap in employer demand for Python backend talent.",
                ),
            )

        return RunnableLambda(_respond)


def _build_test_app(tmp_path: Path, max_per_hour: int = 12):
    store = PersistentMemoryStore(tmp_path / "web_store.json")
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings_threshold=10,
        store_persist_path=str(tmp_path / "web_store.json"),
    )
    graph = build_scout_graph(
        primary_llm=_WebTestLLM(),
        checkpointer=MemorySaver(),
        store=store,
        settings=settings,
    )
    return create_app(
        graph=graph,
        store=store,
        abuse_guard=AbuseGuard(max_scans_per_ip_per_hour=max_per_hour),
        session_manager=SessionManager("test-secret-key"),
    )


@respx.mock
def test_web_api_full_hitl_flow_and_session_isolation(tmp_path: Path) -> None:
    items = [
        {
            "id": f"web-{i}",
            "title": "Backend Engineer",
            "company": {"display_name": f"Co {i}"},
            "location": {"display_name": "Austin, TX"},
            "description": "Python and Postgres",
            "salary_min": 120000,
            "salary_max": 150000,
            "created": "2026-12-08T10:00:00Z",
            "redirect_url": f"https://adzuna.example/web/{i}",
        }
        for i in range(16)
    ]
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(
        return_value=httpx.Response(200, json={"results": items})
    )
    app = _build_test_app(tmp_path)
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}

    home = client.get("/")
    assert home.status_code == 200
    assert "Talent Market Scout Agent" in home.text
    # S4: Security headers present
    assert home.headers["x-frame-options"] == "DENY"
    assert home.headers["x-content-type-options"] == "nosniff"
    assert "strict-transport-security" in home.headers
    assert "content-security-policy" in home.headers
    assert client.head("/").status_code == 200

    # 1. Start ambiguous request (client gets signed session cookie)
    r1 = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "interrupted"
    assert d1["interrupt"]["type"] == "clarification"
    thread_id = d1["thread_id"]

    # S2 & S6: Another unauthenticated client cannot read or resume thread_id
    other_client = TestClient(app)
    assert other_client.get(f"/api/runs/{thread_id}").status_code == 404
    assert (
        other_client.post(
            f"/api/runs/{thread_id}/resume",
            json={"resume": {"answers": ["hijack"]}},
        ).status_code
        == 403
    )

    # 2. Resume with answers -> hits plan_approval pause
    r2 = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"resume": {"answers": ["Backend Engineer", "Austin, TX"]}},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "interrupted"
    assert d2["interrupt"]["type"] == "plan_approval"

    # 3. Approve plan -> completes
    r3 = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"resume": {"approved": True}},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["status"] == "completed"
    assert d3["brief"]["metrics"]["total_relevant"] == 16

    # Preferences stored under caller's verified session, invisible to other_client
    prefs = client.get("/api/preferences").json()
    assert prefs["preferences"]["currency"] == "USD"
    assert other_client.get("/api/preferences").json()["preferences"] == {}


def test_web_api_input_validation_and_rate_limiting(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path, max_per_hour=1)
    client = TestClient(app)

    # S3: Reject 600-char repeated spam & invalid currency before LLM
    r_spam = client.post("/api/runs", json={"role": "A" * 600, "location": "Texas"})
    assert r_spam.status_code == 422

    r_repeat = client.post("/api/runs", json={"role": "AAAAAAAAAAAA", "location": "Texas"})
    assert r_repeat.status_code == 422

    r_cur = client.post(
        "/api/runs",
        json={"role": "Data Analyst", "location": "Bangalore", "currency": "XYZ"},
    )
    assert r_cur.status_code == 422

    # S1: Rate limit enforces 429 on 2nd scan from same IP
    r_ok = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"})
    assert r_ok.status_code == 200
    r_limited = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"})
    assert r_limited.status_code == 429
