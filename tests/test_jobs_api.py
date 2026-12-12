"""Tests for Adzuna and fallback public jobs API clients with mocked HTTP responses."""

from __future__ import annotations

import httpx
import respx

from talent_scout.config import Settings
from talent_scout.tools.jobs_api import (
    ADZUNA_BASE_URL,
    ARBEITNOW_URL,
    REMOTIVE_URL,
    fetch_adzuna_postings,
    fetch_public_postings,
)


@respx.mock
def test_fetch_adzuna_paginates_and_normalizes() -> None:
    settings = Settings(adzuna_app_id="demo_id", adzuna_app_key="demo_key")
    page1_items = [
        {
            "id": f"id-{i}",
            "title": "Data Analyst",
            "company": {"display_name": f"Company {i % 3}"},
            "location": {"display_name": "Bangalore"},
            "description": "Looking for SQL, Python, and Tableau experience.",
            "salary_min": 900000,
            "salary_max": 1200000,
            "created": "2026-12-01T10:00:00Z",
            "redirect_url": f"https://adzuna.example/{i}",
        }
        for i in range(50)
    ]
    page2_items = [
        {
            "id": "id-50",
            "title": "Business Data Analyst",
            "company": {"display_name": "Company X"},
            "location": {"display_name": "Bangalore"},
            "description": "Power BI and Excel required. 5 years experience.",
            "salary_min": 950000,
            "salary_max": 950000,
            "salary_is_predicted": "1",
            "created": "2026-12-10T10:00:00Z",
            "redirect_url": "https://adzuna.example/50",
        }
    ]
    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(
        return_value=httpx.Response(200, json={"results": page1_items})
    )
    respx.get(f"{ADZUNA_BASE_URL}/in/search/2").mock(
        return_value=httpx.Response(200, json={"results": page2_items})
    )

    postings, warning = fetch_adzuna_postings(
        query="Data Analyst",
        location="Bangalore",
        country_code="in",
        max_results=75,
        settings=settings,
    )
    assert warning is None
    assert len(postings) == 51
    assert postings[0].country_code == "in"
    assert postings[0].salary_currency_raw == "INR"
    assert postings[50].salary_is_predicted is True
    assert postings[50].salary_min_raw is None


@respx.mock
def test_fetch_adzuna_handles_rate_limit_gracefully() -> None:
    settings = Settings(adzuna_app_id="demo_id", adzuna_app_key="demo_key")
    respx.get(f"{ADZUNA_BASE_URL}/us/search/1").mock(
        return_value=httpx.Response(429, json={"error": "rate limited"})
    )

    postings, warning = fetch_adzuna_postings(
        query="Data Analyst",
        location="Austin, TX",
        country_code="us",
        max_results=20,
        settings=settings,
    )
    assert postings == []
    assert warning is not None
    assert "429" in warning or "Rate limited" in warning


@respx.mock
def test_fetch_public_postings_merges_and_survives_partial_failure() -> None:
    # Simulate Remotive returning 500 error while Arbeitnow succeeds
    respx.get(REMOTIVE_URL).mock(return_value=httpx.Response(500))
    respx.get(ARBEITNOW_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "slug": "da-berlin",
                        "title": "Junior Data Analyst",
                        "company_name": "EuroTech",
                        "location": "Remote",
                        "remote": True,
                        "description": "Excel and PostgreSQL",
                        "url": "https://arbeitnow.example/da-berlin",
                    }
                ]
            },
        )
    )

    postings, warnings = fetch_public_postings(query="Data Analyst", location="Remote", max_results=20)
    assert len(postings) == 1
    assert any("Remotive" in w for w in warnings)
